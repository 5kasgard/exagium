```hypothesis
Family: label-fm (Factorization Machine, rank 4). Captures all pairwise feature interactions via factorized parameters (O(d*K) inference), unlike label-linear which has none. On this tabular task with mixed ordinal/categorical features, interactions are known to boost accuracy (GBDT achieves 0.866). Expected dev accuracy >0.855 with ~2x label-linear's instruction cost (still << MLP/GBDT). Failure: if dev accuracy <= label-linear (0.8524) or cost exceeds 2000 Ir/item.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
K = 4
LR = 0.05
L2_LIN = 1e-4
L2_FM = 1e-4
BATCH = 256
EPOCHS = 30
SAMPLES = 600000

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)

    W_lin = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    W_fm = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
    bias = np.float32(0.0)

    m_lin = np.zeros_like(W_lin); v_lin = np.zeros_like(W_lin)
    m_fm = np.zeros_like(W_fm); v_fm = np.zeros_like(W_fm)
    m_bias = np.float32(0.0); v_bias = np.float32(0.0)

    t = 0
    max_epochs = min(EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(yb)

            lin = np.zeros(B, np.float32)
            sum_v = np.zeros((B, K), np.float32)
            sum_v2 = np.zeros((B, K), np.float32)
            for j in range(d):
                lin += W_lin[j, xb[:, j]]
                v = W_fm[j, xb[:, j], :]
                sum_v += v
                sum_v2 += v * v
            fm = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
            logit = bias + lin + fm

            p = 1.0 / (1.0 + np.exp(-logit))
            grad = (p - yb).astype(np.float32)

            g_lin = np.zeros_like(W_lin)
            g_fm = np.zeros_like(W_fm)
            g_bias = grad.sum()

            for j in range(d):
                vals = xb[:, j]
                for v in range(256):
                    mask = (vals == v)
                    if not mask.any():
                        continue
                    g_lin[j, v] = grad[mask].sum()
                    sv = sum_v[mask]
                    w_jv = W_fm[j, v, :]
                    g_fm[j, v, :] = np.sum(grad[mask, np.newaxis] * (sv - w_jv), axis=0)

            g_lin += L2_LIN * W_lin
            g_fm += L2_FM * W_fm

            t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8

            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            W_lin -= LR * (m_lin / (1 - beta1 ** t)) / (np.sqrt(v_lin / (1 - beta2 ** t)) + eps)

            m_fm = beta1 * m_fm + (1 - beta1) * g_fm
            v_fm = beta2 * v_fm + (1 - beta2) * g_fm * g_fm
            W_fm -= LR * (m_fm / (1 - beta1 ** t)) / (np.sqrt(v_fm / (1 - beta2 ** t)) + eps)

            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            bias -= LR * (m_bias / (1 - beta1 ** t)) / (math.sqrt(v_bias / (1 - beta2 ** t)) + eps)

    out = struct.pack("<3i f", 0x464D31, d, K, bias)
    out += W_lin.astype("<f4").tobytes()
    out += W_fm.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x464D31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], K = hdr[2];
    float bias = *(float *)(hdr + 3);
    const float *W_lin = (const float *)(hdr + 4);
    const float *W_fm = W_lin + (long)d * 256;
    long expected = 16 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = bias;
        for (int j = 0; j < d; j++)
            logit += W_lin[(long)j * 256 + xi[j]];

        for (int f = 0; f < K; f++) {
            sum_v[f] = 0.0f;
            sum_v2[f] = 0.0f;
        }
        for (int j = 0; j < d; j++) {
            const float *w = W_fm + ((long)j * 256 + xi[j]) * K;
            for (int f = 0; f < K; f++) {
                float v = w[f];
                sum_v[f] += v;
                sum_v2[f] += v * v;
            }
        }
        for (int f = 0; f < K; f++)
            logit += 0.5f * (sum_v[f] * sum_v[f] - sum_v2[f]);

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```