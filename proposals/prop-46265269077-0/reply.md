```hypothesis
Family: label-fm (Factorization Machine with binary output).
Why: Adult income depends on feature interactions (e.g., education × occupation, marital-status × relationship). FM captures all pairwise interactions via low-rank embeddings (K=8), adding only ~32K parameters over linear. Inference uses the sum-of-embeddings trick: O(d·K) = 112 FLOPs/item, faster than MLP16. Beats linear on tabular benchmarks.
Failure: Dev accuracy ≤ 0.8524 (label-linear) or instructions/item ≥ label-linear (719 Ir/item).
```
```python
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 300000, 50


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    n = X.shape[0]
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)
    total_idx = d * 256
    bias = np.float32(0.0)
    w = np.zeros(total_idx, dtype=np.float32)
    V = (rng.uniform(-0.01, 0.01, (total_idx, K))).astype(np.float32)

    m_bias, v_bias = 0.0, 0.0
    m_w = np.zeros_like(w)
    v_w = np.zeros_like(w)
    m_V = np.zeros_like(V)
    v_V = np.zeros_like(V)

    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(idx)

            g_bias = 0.0
            g_w = np.zeros_like(w)
            g_V = np.zeros_like(V)

            for b in range(B):
                x = xb[b]
                indices = np.arange(d, dtype=np.int32) * 256 + x
                lin = bias + w[indices].sum()
                V_sum = V[indices].sum(axis=0)
                V_sq = (V[indices] ** 2).sum()
                inter = 0.5 * (np.dot(V_sum, V_sum) - V_sq)
                score = lin + inter
                p = sigmoid(score)
                g = np.float32(p - yb[b])

                g_bias += g
                g_w[indices] += g
                g_V[indices] += g * (V_sum - V[indices])

            g_bias /= B
            g_w /= B
            g_V /= B

            g_w += L2 * w
            g_V += L2 * V

            t += 1
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            bias -= LR * (m_bias / (1 - beta1 ** t)) / (np.sqrt(v_bias / (1 - beta2 ** t)) + eps)

            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)

            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    magic = 0x464D3130
    out = struct.pack("<4i", magic, d, K, C) + struct.pack("<f", bias) + w.astype("<f4").tobytes() + V.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(wb + 16);
    float bias = *ptr++;
    float *w = ptr; ptr += d * 256;
    float *V = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *V_sum = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = bias;
        for (int j = 0; j < K; j++) V_sum[j] = 0.0f;
        float sum_sq = 0.0f;

        for (int f = 0; f < d; f++) {
            int idx = f * 256 + xi[f];
            linear += w[idx];
            float *v = V + (long)idx * K;
            for (int j = 0; j < K; j++) {
                float val = v[j];
                V_sum[j] += val;
                sum_sq += val * val;
            }
        }
        float dot = 0.0f;
        for (int j = 0; j < K; j++) dot += V_sum[j] * V_sum[j];
        float inter = 0.5f * (dot - sum_sq);
        float score = linear + inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```