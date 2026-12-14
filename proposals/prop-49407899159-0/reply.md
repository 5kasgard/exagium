```hypothesis
Factorization Machine (FM) with rank-2 pairwise interactions (label-fm2). The 8×8 digit images have strong local spatial correlations (strokes, loops) that a linear model misses; a low-rank quadratic term captures these at O(k·d) cost. With k=2 factors per class, we add only 2×64×10≈1.3k parameters. Expect dev accuracy ≥0.970 (beating label-linear's 0.961) at ~8000 Ir/item (below label-mlp16's 8686). Failure: accuracy ≤0.962 or Ir/item ≥12000.
```
```python
"""Factorization Machine (rank-k=2) for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Exports per-byte lookup tables for linear and interaction terms.
Format: magic 0x464D3231, d, k, C; float32 T_lin[d][256][C], T_inter[d][256][C*k], bias[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
K = 2  # factorization rank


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
    d, C = card["input"]["bytes"], card["classes"]

    rng = np.random.default_rng(SEED)

    # Ordinal z-score encoding per pixel
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Xz = (X - mu) / sd  # (n, d) float64

    # Parameters per class: bias[C], w[C][d], V[C][d][K]
    bias = np.zeros(C, np.float32)
    w = (rng.normal(0, 0.01, (C, d))).astype(np.float32)
    V = (rng.normal(0, 0.01, (C, d, K))).astype(np.float32)

    params = [bias, w, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xz.shape[0]
    Xz32 = Xz.astype(np.float32)
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xz32[idx]          # (b, d)
            yy = y[idx]            # (b,)

            # Scores: (b, C)
            # linear part
            scores = x @ w.T + bias  # (b, C)
            # interaction part per class
            for c in range(C):
                # Vc: (d, K)
                Vc = V[c]
                # x @ Vc -> (b, K)
                xv = x @ Vc
                # 0.5 * (sum(xv)^2 - sum(xv^2)) per factor
                inter = 0.5 * ((xv.sum(axis=1) ** 2) - (xv ** 2).sum(axis=1))
                scores[:, c] += inter

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_scores = (probs / len(yy)).astype(np.float32)  # (b, C)

            # Gradients
            g_bias = grad_scores.sum(axis=0).astype(np.float32)  # (C,)
            g_w = (grad_scores.T @ x).astype(np.float32) + L2 * w  # (C, d)

            g_V = np.zeros_like(V)
            for c in range(C):
                gc = grad_scores[:, c:c+1]  # (b, 1)
                xv = x @ V[c]               # (b, K)
                sum_xv = xv.sum(axis=1, keepdims=True)  # (b, 1)
                # d/dV = x^T @ (gc * (sum_xv - xv))  [broadcast over K]
                # For each factor f: sum_b gc_b * (sum_xv_b - xv_b,f) * x_b
                # = x^T @ (gc * (sum_xv - xv))
                g_V[c] = (x.T @ (gc * (sum_xv - xv))).astype(np.float32) + L2 * V[c]

            grads = [g_bias, g_w, g_V]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Build lookup tables: fold encoding (v - mu)/sd into weights
    # T_lin[j][v][c] = w[c][j] * (v - mu[j]) / sd[j]
    # T_inter[j][v][c*K + f] = V[c][j][f] * (v - mu[j]) / sd[j]
    vals = np.arange(256, dtype=np.float32)
    T_lin = np.zeros((d, 256, C), np.float32)
    T_inter = np.zeros((d, 256, C * K), np.float32)
    for j in range(d):
        enc = (vals - mu[j]) / sd[j]  # (256,)
        T_lin[j, :, :] = enc[:, None] * w[:, j][None, :]  # (256, C)
        for f in range(K):
            T_inter[j, :, f::K] = enc[:, None] * V[:, j, f][None, :]  # (256, C)

    # Pack: magic, d, K, C; T_lin, T_inter, bias
    magic = 0x464D3231  # 'FM21'
    header = struct.pack("<4i", magic, d, K, C)
    out = header + T_lin.astype("<f4").tobytes() + T_inter.astype("<f4").tobytes() + bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine (rank K) inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: 1 byte class (argmax).
 * Weights format: magic 0x464D3231, d, K, C; float32 T_lin[d][256][C], T_inter[d][256][C*K], bias[C]. */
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 8) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * C * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *T_lin = (const float *)(hd + 4);
    const float *T_inter = T_lin + (long)d * 256 * C;
    const float *bias = T_inter + (long)d * 256 * C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *S = malloc(sizeof(float) * C * K);
    float *Q = malloc(sizeof(float) * C * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            scores[c] = bias[c];
            for (int f = 0; f < K; f++) { S[c * K + f] = 0.0f; Q[c * K + f] = 0.0f; }
        }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin_row = T_lin + ((long)j * 256 + v) * C;
            const float *inter_row = T_inter + ((long)j * 256 + v) * C * K;
            for (int c = 0; c < C; c++) {
                scores[c] += lin_row[c];
                for (int f = 0; f < K; f++) {
                    float t = inter_row[c * K + f];
                    S[c * K + f] += t;
                    Q[c * K + f] += t * t;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            for (int f = 0; f < K; f++) {
                float sf = S[c * K + f];
                scores[c] += 0.5f * (sf * sf - Q[c * K + f]);
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```