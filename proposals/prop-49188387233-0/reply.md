```hypothesis
Family: label-fm (Factorization Machine with low-rank pairwise interactions).
Reason: Optdigits pixels exhibit local correlations; pairwise interactions capture stroke patterns better than a linear model, while a rank-4 factorization keeps parameters (≈3.3 MB) and inference cost (O(d·k·C)) low.
Failure indicator: If dev accuracy ≤ 0.9613 (label-linear) or instructions/item exceed 2× label-linear, the added complexity is not justified.
```

```python
"""Factorization Machine family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes ordinal bytes as z-scored values. Learns per-class linear weights and
per-class factor vectors (rank k=4). Exports as per-byte lookup tables:
magic 0x464D31, d, C, k; float32 bias[C], linear[d][256][C], factor[d][256][C*k]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K = 4  # factor rank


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
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # ordinal encoding: z-score per feature
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)  # (n, d)

    # parameters
    bias = np.zeros(C, np.float32)
    w = (rng.normal(0, 0.01, (d, C))).astype(np.float32)
    v = (rng.normal(0, 0.01, (d, C, K))).astype(np.float32)

    # Adam state
    params = [bias, w, v]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    n = Z.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]          # (b, d)
            yy = y[idx]         # (b,)
            b = z.shape[0]

            # forward
            lin = z @ w                     # (b, C)
            a = np.einsum('bd,dck->bck', z, v)   # (b, C, k)
            a_sq = np.einsum('bd,dck->bck', z**2, v**2)  # (b, C, k)
            inter = 0.5 * np.sum(a**2 - a_sq, axis=2)    # (b, C)
            scores = bias + lin + inter                   # (b, C)

            # softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            probs /= b                                      # (b, C)  dL/dscores

            # gradients
            g_bias = probs.sum(axis=0)                      # (C,)
            g_w = z.T @ probs + L2 * w                      # (d, C)

            # g_v: for each (d, c, k)
            # dL/dv_{j,c,f} = sum_b g_{b,c} * (a_{b,c,f} * z_{b,j} - v_{j,c,f} * z_{b,j}^2)
            # vectorized:
            g_v = np.einsum('bc,bck,bd->dck', probs, a, z) - np.einsum('bc,bd,dck->dck', probs, z**2, v)
            g_v += L2 * v

            grads = [g_bias, g_w, g_v]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v_adam = state[i]
                m *= 0.9; m += 0.1 * gr
                v_adam *= 0.999; v_adam += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v_adam / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # build lookup tables for all 256 byte values
    linear_table = np.zeros((d, 256, C), np.float32)
    factor_table = np.zeros((d, 256, C * K), np.float32)
    for j in range(d):
        for val in range(256):
            z_val = (val - mu[j]) / sd[j]
            for c in range(C):
                linear_table[j, val, c] = w[j, c] * z_val
                for f in range(K):
                    factor_table[j, val, c * K + f] = v[j, c, f] * z_val

    # pack weights
    magic = 0x464D31  # "FM1"
    out = struct.pack("<4i", magic, d, C, K)
    out += bias.astype("<f4").tobytes()
    out += linear_table.astype("<f4").tobytes()
    out += factor_table.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights format: int32 magic(0x464D31), d, C, k; float32 bias[C], linear[d][256][C], factor[d][256][C*k]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], k = hd[3];
    if (C < 1 || C > 256 || k < 1 || k > 16) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16L + 4L * C + 4L * d * 256 * C * (1L + k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *factor = linear + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float acc_lin[256];       // max C=256
    float acc_fac[256][16];   // max C=256, k=16
    float acc_fac_sq[256][16];

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        for (int c = 0; c < C; c++) {
            acc_lin[c] = 0.0f;
            for (int f = 0; f < k; f++) { acc_fac[c][f] = 0.0f; acc_fac_sq[c][f] = 0.0f; }
        }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin_ptr = linear + ((long)j * 256 + v) * C;
            const float *fac_ptr = factor + ((long)j * 256 + v) * C * k;
            for (int c = 0; c < C; c++) {
                acc_lin[c] += lin_ptr[c];
                for (int f = 0; f < k; f++) {
                    float fac = fac_ptr[(long)c * k + f];
                    acc_fac[c][f] += fac;
                    acc_fac_sq[c][f] += fac * fac;
                }
            }
        }

        unsigned char best = 0;
        float best_score = -1e30f;
        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int f = 0; f < k; f++) {
                float a = acc_fac[c][f];
                inter += a * a - acc_fac_sq[c][f];
            }
            inter *= 0.5f;
            float score = bias[c] + acc_lin[c] + inter;
            if (score > best_score) { best_score = score; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```