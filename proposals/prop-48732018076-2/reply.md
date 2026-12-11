```hypothesis
Factorization Machine (FM) with k=8 embeddings per feature value. FMs capture all pairwise feature interactions in O(d*k) time using the kernel trick (sum_v^2 - sum_v_sq), which is ideal for this tabular task with 14 mixed ordinal/categorical features quantized to 256 bins. The linear model (0.8524) cannot model interactions; GBDT (0.8664) does but at 10x CPU cost. FM should beat linear by modeling interactions (e.g., education×occupation) while staying near linear's speed (~1000 Ir/item). If dev accuracy ≤0.8524, interactions aren't helpful or k=8 underfits; if Ir/item >3000, the O(d*k) kernel isn't fast enough in practice.
```
```python
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 256, 600000, 100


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
    C = card["classes"]
    assert C == 2
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    bias = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    V = rng.uniform(-0.01, 0.01, (d, 256, K)).astype(np.float32)

    m_bias, v_bias = 0.0, 0.0
    m_w = np.zeros_like(w); v_w = np.zeros_like(w)
    m_V = np.zeros_like(V); v_V = np.zeros_like(V)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(yb)

            logits = np.full(B, bias, dtype=np.float32)
            sum_v = np.zeros((B, K), dtype=np.float32)
            sum_v_sq = np.zeros((B, K), dtype=np.float32)

            for j in range(d):
                xj = xb[:, j]
                logits += w[j, xj]
                v_j = V[j, xj]
                sum_v += v_j
                sum_v_sq += v_j * v_j

            interaction = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)
            logits += interaction

            sig = 1.0 / (1.0 + np.exp(-logits))
            dlogit = sig - yb

            g_bias = np.mean(dlogit)
            g_w = np.zeros_like(w)
            g_V = np.zeros_like(V)

            for j in range(d):
                xj = xb[:, j]
                np.add.at(g_w[j], xj, dlogit)
                diff = sum_v - V[j, xj]
                grad_V = diff * dlogit[:, None]
                np.add.at(g_V[j], xj, grad_V)

            g_w /= B
            g_V /= B

            g_w += L2 * w
            g_V += L2 * V
            g_bias += L2 * bias

            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            bias -= LR * (m_bias / (1 - beta1 ** t)) / (np.sqrt(v_bias / (1 - beta2 ** t)) + eps)

            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)

            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    out = struct.pack("<4i", 0x464D2031, d, K, C)
    out += struct.pack("<f", bias)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x464D2031) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || K <= 0 || K > 64 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * d * 256 * (1 + K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *w = bias + 1;
    const float *V = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_v[64], sum_v_sq[64];
    unsigned char pred;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = bias[0];
        for (int m = 0; m < K; m++) { sum_v[m] = 0.0f; sum_v_sq[m] = 0.0f; }

        for (int j = 0; j < d; j++) {
            int idx = xi[j];
            logit += w[(long)j * 256 + idx];
            const float *v_ptr = V + ((long)j * 256 + idx) * K;
            for (int m = 0; m < K; m++) {
                float v = v_ptr[m];
                sum_v[m] += v;
                sum_v_sq[m] += v * v;
            }
        }
        float interaction = 0.0f;
        for (int m = 0; m < K; m++) {
            interaction += sum_v[m] * sum_v[m] - sum_v_sq[m];
        }
        logit += 0.5f * interaction;
        pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```