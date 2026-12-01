```hypothesis
Family: label-fm (Factorization Machine on per-column byte embeddings).
Why: Adult has 14 columns mixing ordinal and high-cardinality categorical features. A low-rank pairwise interaction model (K=4) captures column-column interactions missed by linear models while keeping inference cost O(d*K) per item. The per-column 256-value lookup tables fit the existing record format and allow fast vectorized inference. With d=14, K=4, C=2 the model has ~21k parameters (86 KiB), similar to label-linear but with second-order terms.
Failure signal: If dev accuracy does not exceed label-linear (0.8524) or inference cost exceeds ~1500 Ir/item, the family does not justify its complexity.
```

```python
"""label-fm: Factorization Machine with per-column byte embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib + numpy only.
Weights format: int32 magic=0x464D4C31, d, K, C; float32 T1[d][256][C], T2[d][256][K], W_inter[K][C].
T1 = linear weights per (column, value, class). T2 = embedding per (column, value, factor).
W_inter maps K interaction factors to C classes. Inference: linear + 0.5*(sum_e^2 - sum_sq_e) @ W_inter.
"""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100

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
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # T1: (d, 256, C) linear weights
    T1 = (rng.standard_normal((d, 256, C), dtype=np.float32) * 0.01).astype(np.float32)
    # T2: (d, 256, K) embeddings
    T2 = (rng.standard_normal((d, 256, K), dtype=np.float32) * 0.01).astype(np.float32)
    # W_inter: (K, C)
    W_inter = (rng.standard_normal((K, C), dtype=np.float32) * 0.01).astype(np.float32)

    params = [T1, T2, W_inter]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)

            # Linear scores: sum_j T1[j, xb[:,j], :] -> (B, C)
            linear = np.zeros((B, C), dtype=np.float32)
            for j in range(d):
                linear += T1[j, xb[:, j], :]

            # Embeddings sum and sum of squares
            sum_e  = np.zeros((B, K), dtype=np.float32)
            sum_sq = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                e = T2[j, xb[:, j], :]          # (B, K)
                sum_e  += e
                sum_sq += e * e

            interaction = 0.5 * (sum_e * sum_e - sum_sq)   # (B, K)
            scores = linear + interaction @ W_inter        # (B, C)

            # Softmax cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            grad_scores = probs
            grad_scores[np.arange(B), yb] -= 1.0
            grad_scores /= B

            # Backprop
            grad_W_inter = interaction.T @ grad_scores                     # (K, C)
            grad_interaction = grad_scores @ W_inter.T                     # (B, K)
            grad_sum_e = grad_interaction * sum_e                          # (B, K)
            grad_sum_sq = -0.5 * grad_interaction                          # (B, K)

            grad_T1 = np.zeros_like(T1)
            grad_T2 = np.zeros_like(T2)
            for j in range(d):
                v = xb[:, j]
                np.add.at(grad_T1[j], v, grad_scores)
                e = T2[j, v, :]
                grad_e = grad_sum_e + 2.0 * e * grad_sum_sq
                np.add.at(grad_T2[j], v, grad_e)

            grads = [grad_T1, grad_T2, grad_W_inter]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1.0 - 0.9 ** t)
                v_hat = v / (1.0 - 0.999 ** t)
                p -= LR * (m_hat / (np.sqrt(v_hat) + 1e-8) + L2 * p)

    # Write weights
    magic = 0x464D4C31  # "FML1"
    header = struct.pack("<4i", magic, d, K, C)
    # T1, T2, W_inter in little-endian float32
    body = T1.astype("<f4").tobytes() + T2.astype("<f4").tobytes() + W_inter.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: 1 byte class index.
 * Weights layout: int32 magic=0x464D4C31, d, K, C; float32 T1[d][256][C], T2[d][256][K], W_inter[K][C].
 * Computes linear = sum_j T1[j][x_j], interaction = 0.5*(sum_e^2 - sum_sq_e), score = linear + interaction @ W_inter.
 */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 256 || d < 1 || d > 256) {
        fprintf(stderr, "bad header dims\n"); return 3;
    }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * K + (long)K * C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *T1 = (const float *)(hd + 4);
    const float *T2 = T1 + (long)d * 256 * C;
    const float *W_inter = T2 + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *linear = (float *)malloc(sizeof(float) * C);
    float *sum_e = (float *)malloc(sizeof(float) * K);
    float *sum_sq = (float *)malloc(sizeof(float) * K);
    float *interaction = (float *)malloc(sizeof(float) * K);
    float *score = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) linear[c] = 0.0f;
        for (int kk = 0; kk < K; kk++) { sum_e[kk] = 0.0f; sum_sq[kk] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *t1 = T1 + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) linear[c] += t1[c];

            const float *t2 = T2 + ((long)j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) {
                float e = t2[kk];
                sum_e[kk] += e;
                sum_sq[kk] += e * e;
            }
        }

        for (int kk = 0; kk < K; kk++) {
            interaction[kk] = 0.5f * (sum_e[kk] * sum_e[kk] - sum_sq[kk]);
        }

        for (int c = 0; c < C; c++) {
            float acc = linear[c];
            for (int kk = 0; kk < K; kk++) acc += interaction[kk] * W_inter[(long)kk * C + c];
            score[c] = acc;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```