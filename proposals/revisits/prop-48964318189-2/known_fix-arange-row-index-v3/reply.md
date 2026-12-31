```hypothesis
Family: label-fm (Factorization Machine with rank 2). The Adult dataset has known pairwise interactions (e.g., education × occupation) that a linear model misses. A rank-2 FM adds only 2 latent dimensions per feature value, capturing interactions with O(d·rank) extra inference work. This should beat label-linear accuracy (0.8524) while keeping CPU cost close to linear (≈1000 Ir/item). Failure if dev accuracy ≤ 0.8524 or cost > 2× label-linear.
```
```python
import json, math, struct, sys
import numpy as np

RANK = 2
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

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
    d = card["input"]["bytes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    linear_w = rng.normal(0, 0.01, size=(d, 256)).astype(np.float32)
    latent = rng.normal(0, 0.01, size=(d, 256, RANK)).astype(np.float32)
    bias = np.float32(0.0)

    m_linear = np.zeros_like(linear_w); v_linear = np.zeros_like(linear_w)
    m_latent = np.zeros_like(latent); v_latent = np.zeros_like(latent)
    m_bias = np.float32(0.0); v_bias = np.float32(0.0)
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(yb)

            linear_sum = np.sum(linear_w[np.arange(d), xb.T], axis=0)
            sum_v = np.zeros((B, RANK), dtype=np.float32)
            sum_v2 = np.zeros((B, RANK), dtype=np.float32)
            for j in range(d):
                v = latent[j, xb[:, j]]
                sum_v += v
                sum_v2 += v * v
            fm = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
            logit = bias + linear_sum + fm
            p = 1.0 / (1.0 + np.exp(-logit))
            grad = (p - yb).astype(np.float32)

            g_linear = np.zeros_like(linear_w)
            g_latent = np.zeros_like(latent)
            g_bias = np.float32(0.0)

            g_bias = grad.sum()
            for j in range(d):
                np.add.at(g_linear[j], xb[:, j], grad)
                v = latent[j, xb[:, j]]
                g_latent_j = grad[:, None] * (sum_v - v)
                np.add.at(g_latent[j], xb[:, j], g_latent_j)

            g_linear += L2 * linear_w
            g_latent += L2 * latent

            t += 1
            m_linear = 0.9 * m_linear + 0.1 * g_linear
            v_linear = 0.999 * v_linear + 0.001 * g_linear * g_linear
            m_hat = m_linear / (1 - 0.9 ** t)
            v_hat = v_linear / (1 - 0.999 ** t)
            linear_w -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            m_latent = 0.9 * m_latent + 0.1 * g_latent
            v_latent = 0.999 * v_latent + 0.001 * g_latent * g_latent
            m_hat = m_latent / (1 - 0.9 ** t)
            v_hat = v_latent / (1 - 0.999 ** t)
            latent -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            m_bias = 0.9 * m_bias + 0.1 * g_bias
            v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias
            m_hat = m_bias / (1 - 0.9 ** t)
            v_hat = v_bias / (1 - 0.999 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x464D4C31
    out = struct.pack("<3i", magic, d, RANK)
    out += linear_w.astype("<f4").tobytes()
    out += latent.astype("<f4").tobytes()
    out += struct.pack("<f", bias)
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], rank = hd[2];
    if (d != 14 || rank != 2) { fprintf(stderr, "unexpected d or rank\n"); return 3; }
    long expected = 12 + 4L * d * 256 * (1 + rank) + 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *linear_w = (float *)(wb + 12);
    float *latent = linear_w + d * 256;
    float bias = *((float *)(latent + d * 256 * rank));

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char pred;
    float sum_v[2], sum_v2[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float linear_sum = 0.0f;
        sum_v[0] = sum_v[1] = 0.0f;
        sum_v2[0] = sum_v2[1] = 0.0f;
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            linear_sum += linear_w[j * 256 + v];
            float *lv = latent + (j * 256 + v) * rank;
            for (int r = 0; r < rank; r++) {
                float val = lv[r];
                sum_v[r] += val;
                sum_v2[r] += val * val;
            }
        }
        float fm = 0.0f;
        for (int r = 0; r < rank; r++) fm += sum_v[r] * sum_v[r] - sum_v2[r];
        fm *= 0.5f;
        float logit = bias + linear_sum + fm;
        pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```