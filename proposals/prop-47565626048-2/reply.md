```hypothesis
Factorization Machine (FM) with class-specific embeddings captures pairwise feature interactions crucial for tabular data like Adult. With 14 columns and 256 values each, a small embedding dimension (k=8) adds only ~64k parameters, keeping inference fast (~1k ops/item). It should beat linear logistic regression (label-linear) by modeling interactions. If dev accuracy <= 0.8524 (label-linear), the FM fails to justify its complexity.
```
```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Exports: magic 0x464D4C31, d, K, C; float32 L[C][d][256], E[C][d][256][K]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K = 8  # embedding dimension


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
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters: L[C, d, 256], E[C, d, 256, K]
    scale_L = 1.0 / math.sqrt(256.0)
    scale_E = 1.0 / math.sqrt(K)
    L = rng.normal(0, scale_L, (C, d, 256)).astype(np.float32)
    E = rng.normal(0, scale_E, (C, d, 256, K)).astype(np.float32)

    # Adam state
    m_L = np.zeros_like(L)
    v_L = np.zeros_like(L)
    m_E = np.zeros_like(E)
    v_E = np.zeros_like(E)

    t = 0
    num_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(num_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # Forward
            scores = np.zeros((B, C), dtype=np.float32)
            emb_sum = np.zeros((B, C, K), dtype=np.float32)
            emb_sum_sq = np.zeros((B, C, K), dtype=np.float32)

            for c in range(C):
                # Linear part
                for j in range(d):
                    scores[:, c] += L[c, j, xb[:, j]]
                # Embeddings sum and sum of squares
                for j in range(d):
                    e = E[c, j, xb[:, j]]  # (B, K)
                    emb_sum[:, c] += e
                    emb_sum_sq[:, c] += e * e
                # Interaction
                inter = 0.5 * np.sum(emb_sum[:, c] ** 2 - emb_sum_sq[:, c], axis=1)
                scores[:, c] += inter

            # Softmax and loss gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)  # (B, C)
            grad_scores = probs
            grad_scores[np.arange(B), yb] -= 1.0
            grad_scores /= B  # (B, C)

            # Gradients for L and E
            grad_L = np.zeros_like(L)
            grad_E = np.zeros_like(E)

            for c in range(C):
                g = grad_scores[:, c]  # (B,)
                # Linear gradients
                for j in range(d):
                    np.add.at(grad_L[c, j], xb[:, j], g)
                # Embedding gradients
                # d(interaction)/dE = g * (emb_sum - e)
                for j in range(d):
                    e = E[c, j, xb[:, j]]  # (B, K)
                    # (emb_sum[:,c] - e) shape (B, K)
                    # multiply by g[:, None]
                    delta = (emb_sum[:, c] - e) * g[:, None]
                    # accumulate into grad_E[c, j, xb[:, j]]
                    for f in range(K):
                        np.add.at(grad_E[c, j, :, f], xb[:, j], delta[:, f])

            # L2 regularization
            grad_L += L2 * L
            grad_E += L2 * E

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            for param, grad, m, v in [(L, grad_L, m_L, v_L), (E, grad_E, m_E, v_E)]:
                m *= beta1
                m += (1 - beta1) * grad
                v *= beta2
                v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    magic = 0x464D4C31  # 'FML1'
    header = struct.pack("<4i", magic, d, K, C)
    # L: C, d, 256
    L_bytes = L.astype("<f4").tobytes()
    # E: C, d, 256, K
    E_bytes = E.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + L_bytes + E_bytes)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks.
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16L + 4L * (C * d * 256 + C * d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *L = (const float *)(hd + 4);
    const float *E = L + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[2];
    float emb_sum[2][8];
    float emb_sum_sq[2][8];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            scores[c] = 0.0f;
            for (int f = 0; f < K; f++) {
                emb_sum[c][f] = 0.0f;
                emb_sum_sq[c][f] = 0.0f;
            }
        }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            for (int c = 0; c < C; c++) {
                // Linear
                scores[c] += L[((long)c * d + j) * 256 + v];
                // Embeddings
                const float *e = E + ((long)c * d * 256 + j * 256 + v) * K;
                for (int f = 0; f < K; f++) {
                    float val = e[f];
                    emb_sum[c][f] += val;
                    emb_sum_sq[c][f] += val * val;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int f = 0; f < K; f++) {
                float s = emb_sum[c][f];
                inter += 0.5f * (s * s - emb_sum_sq[c][f]);
            }
            scores[c] += inter;
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```