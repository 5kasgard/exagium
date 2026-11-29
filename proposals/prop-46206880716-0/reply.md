```hypothesis
Family: label-fm (Factorization Machine with low-rank pairwise interactions).
Reason: Adult has 14 quantized features (mix of ordinal/categorical) where interactions matter (e.g., education × occupation). A degree-2 FM captures these with O(d*k) parameters (k=4) and adds only ~500 FLOPs/item vs. linear's ~30, so it should beat label-linear's 0.8524 accuracy while staying fast.
Failure: If dev accuracy ≤ 0.8524 or instructions/item > 2000 (label-linear is 719), the model does not justify its complexity.
```

```python
"""Factorization Machine for tabular label tasks (binary). 
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: int32 magic 0x314C4D46 ('FML1'), d, C, k;
float32 W_lin[C][d][256], V[C][d][256][k] (all little-endian)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
K = 4              # embedding dimension
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 20
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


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
    d = X.shape[1]
    C = card["classes"]
    assert C == 2, "This FM implementation expects binary classification"

    rng = np.random.default_rng(SEED)

    # Parameters: linear weights (C, d, 256) and embeddings (C, d, 256, K)
    W_lin = rng.normal(0, 0.01, size=(C, d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, size=(C, d, 256, K)).astype(np.float32)

    # Adam state
    m_W = np.zeros_like(W_lin)
    v_W = np.zeros_like(W_lin)
    m_V = np.zeros_like(V)
    v_V = np.zeros_like(V)
    t = 0

    n = X.shape[0]
    indices = np.arange(n)

    for epoch in range(EPOCHS):
        rng.shuffle(indices)
        for start in range(0, n, BATCH):
            idx = indices[start:start + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward pass: compute scores for each class
            scores = np.zeros((B, C), dtype=np.float32)
            # We'll store intermediate sums for backward
            S = np.zeros((C, B, K), dtype=np.float32)      # sum of embeddings per class per sample
            sq_sum = np.zeros((C, B, K), dtype=np.float32) # sum of squares of embeddings

            for c in range(C):
                # Linear term
                lin = np.zeros(B, dtype=np.float32)
                for j in range(d):
                    lin += W_lin[c, j, xb[:, j]]
                # Embeddings
                emb = np.zeros((B, d, K), dtype=np.float32)
                for j in range(d):
                    emb[:, j, :] = V[c, j, xb[:, j], :]
                # Sum and squared sum over features
                S[c] = emb.sum(axis=1)           # (B, K)
                sq_sum[c] = (emb * emb).sum(axis=1)
                # Interaction term
                inter = 0.5 * ((S[c] * S[c] - sq_sum[c]).sum(axis=1))
                scores[:, c] = lin + inter

            # Softmax + cross-entropy
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            # Gradient of loss w.r.t. scores
            dscores = probs
            dscores[np.arange(B), yb] -= 1.0
            dscores /= B  # (B, C)

            # Backward pass
            # Gradients for linear weights
            grad_W = np.zeros_like(W_lin)
            for c in range(C):
                dc = dscores[:, c]  # (B,)
                for j in range(d):
                    # Accumulate gradient for each feature value
                    np.add.at(grad_W[c, j], xb[:, j], dc)

            # Gradients for embeddings
            grad_V = np.zeros_like(V)
            for c in range(C):
                dc = dscores[:, c]  # (B,)
                # For each feature j: dInter/dV_{j} = dc * (S[c] - V_j)
                for j in range(d):
                    V_j = V[c, j, xb[:, j], :]          # (B, K)
                    # (S[c] - V_j) shape (B, K)
                    grad_vj = dc[:, None] * (S[c] - V_j)  # (B, K)
                    # Accumulate into grad_V
                    np.add.at(grad_V[c, j], xb[:, j], grad_vj)

            # Add L2 regularization
            grad_W += L2 * W_lin
            grad_V += L2 * V

            # Adam update
            t += 1
            # Linear weights
            m_W = BETA1 * m_W + (1 - BETA1) * grad_W
            v_W = BETA2 * v_W + (1 - BETA2) * (grad_W * grad_W)
            m_hat_W = m_W / (1 - BETA1 ** t)
            v_hat_W = v_W / (1 - BETA2 ** t)
            W_lin -= LR * m_hat_W / (np.sqrt(v_hat_W) + EPS)

            # Embeddings
            m_V = BETA1 * m_V + (1 - BETA1) * grad_V
            v_V = BETA2 * v_V + (1 - BETA2) * (grad_V * grad_V)
            m_hat_V = m_V / (1 - BETA1 ** t)
            v_hat_V = v_V / (1 - BETA2 ** t)
            V -= LR * m_hat_V / (np.sqrt(v_hat_V) + EPS)

    # Write weights.bin
    magic = 0x314C4D46  # 'FML1' little-endian
    header = struct.pack("<4i", magic, d, C, K)
    out = header + W_lin.astype("<f4").tobytes() + V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for binary label tasks.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (d=14). Output: one byte class index (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x314C4D46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    if (C != 2 || d != 14 || K != 4) { fprintf(stderr, "unexpected dims: d=%d C=%d K=%d\n", d, C, K); return 3; }

    size_t expected_floats = (size_t)C * d * 256 + (size_t)C * d * 256 * K;
    if (nw != 16 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_lin = (const float *)(hd + 4);
    const float *V = W_lin + (size_t)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float S[2][4];       // sum of embeddings per class
    float sq_sum[2][4];  // sum of squares per class

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float scores[2] = {0.0f, 0.0f};
        for (int c = 0; c < C; c++) {
            // Linear term
            float lin = 0.0f;
            for (int j = 0; j < d; j++) {
                lin += W_lin[(c * d + j) * 256 + xi[j]];
            }
            // Embeddings: compute S and sq_sum
            for (int u = 0; u < K; u++) {
                S[c][u] = 0.0f;
                sq_sum[c][u] = 0.0f;
            }
            for (int j = 0; j < d; j++) {
                const float *v = V + ((c * d + j) * 256 + xi[j]) * K;
                for (int u = 0; u < K; u++) {
                    float val = v[u];
                    S[c][u] += val;
                    sq_sum[c][u] += val * val;
                }
            }
            // Interaction term
            float inter = 0.0f;
            for (int u = 0; u < K; u++) {
                inter += S[c][u] * S[c][u] - sq_sum[c][u];
            }
            inter *= 0.5f;
            scores[c] = lin + inter;
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```