```hypothesis
Family: label-fm (Factorization Machine with k=8 latent factors).
Why: Adult income has strong pairwise interactions (education×occupation, marital-status×relationship) that linear models miss. The data is already quantile-binned/category-indexed (256 values per feature), making it ideal for embedding-based FM. FM computes interactions in O(d·k) via the ∑v_j·v_j' = ½(‖∑v_j‖² - ∑‖v_j‖²) trick, adding minimal inference cost over label-linear.
Failure indicator: dev accuracy ≤ 0.8524 (label-linear) or instructions/item > 2× label-linear.
```
```python
"""Factorization Machine family for tabular tasks with byte features (0..255).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Exports: magic 0x464D5F31, d, C, k, bias[C], linear[C][d][256], V[C][d][256][k] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100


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
    d, C = X.shape[1], card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters
    bias = np.zeros(C, np.float32)
    linear = rng.normal(0, 0.01, (C, d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (C, d, 256, K)).astype(np.float32)

    params = [bias, linear, V]
    # Adam state: (m, v) for each param array
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # Forward pass: compute scores (B, C)
            scores = np.zeros((B, C), np.float32)
            s_vec = np.zeros((B, C, K), np.float32)   # Σ_j v_cj
            sq = np.zeros((B, C), np.float32)         # Σ_j ‖v_cj‖²
            for c in range(C):
                # Linear part
                lin = bias[c] + np.sum(linear[c, np.arange(d), xb.T], axis=1).T  # (B,)
                # Interaction part via FM trick
                for j in range(d):
                    v = V[c, j, xb[:, j]]            # (B, K)
                    s_vec[:, c] += v
                    sq[:, c] += np.sum(v * v, axis=1)
                inter = 0.5 * (np.sum(s_vec[:, c] * s_vec[:, c], axis=1) - sq[:, c])
                scores[:, c] = lin + inter

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = (probs / B).astype(np.float32)   # (B, C)

            # Gradients
            dbias = grad_scores.sum(axis=0)                # (C,)
            dlinear = np.zeros_like(linear)
            dV = np.zeros_like(V)

            for c in range(C):
                g = grad_scores[:, c]                      # (B,)
                # Linear gradient
                for j in range(d):
                    np.add.at(dlinear[c, j], xb[:, j], g)
                # V gradient
                for j in range(d):
                    xj = xb[:, j]                          # (B,)
                    v_vals = V[c, j, xj]                   # (B, K)
                    s_vals = s_vec[:, c]                   # (B, K)
                    # Contribution: g[:,None] * (s_vals - v_vals)
                    contrib = g[:, None] * (s_vals - v_vals)
                    for f in range(K):
                        np.add.at(dV[c, j, :, f], xj, contrib[:, f])

            grads = [dbias, dlinear, dV]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * (m_hat / (np.sqrt(v_hat) + 1e-8) + L2 * p)

    # Pack weights
    # magic, d, C, K
    out = struct.pack("<4i", 0x464D5F31, d, C, K)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D5F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    if (d <= 0 || C <= 0 || C > 256 || K <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 16
        + (size_t)C * 4
        + (size_t)C * d * 256 * 4
        + (size_t)C * d * 256 * K * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *V = linear + (size_t)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_vec = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            float lin = bias[c];
            memset(sum_vec, 0, sizeof(float) * K);
            float sq = 0.0f;

            for (int j = 0; j < d; j++) {
                unsigned char v = xi[j];
                const float *w = linear + ((size_t)c * d * 256 + j * 256 + v);
                lin += w[0];

                const float *vptr = V + ((size_t)c * d * 256 * K + j * 256 * K + v * K);
                for (int f = 0; f < K; f++) {
                    float val = vptr[f];
                    sum_vec[f] += val;
                    sq += val * val;
                }
            }
            float dot = 0.0f;
            for (int f = 0; f < K; f++) dot += sum_vec[f] * sum_vec[f];
            float inter = 0.5f * (dot - sq);
            scores[c] = lin + inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(sum_vec);
    free(scores);
    return 0;
}
```