```hypothesis
We propose a Factorization Machine (FM) family with per-class embeddings (k=4). FMs capture pairwise feature interactions via low-rank embeddings, which are crucial for tabular data with mixed categorical/ordinal features (e.g., education × occupation). This adds only ~2× parameters over linear but should surpass label-linear (0.8524) accuracy. If dev accuracy ≤ 0.8524 or inference cost > label-mlp16 (2325 Ir/item), the hypothesis fails.
```

```python
"""Factorization Machine family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D4C31, d, k, C; float32 biases[C]; then per class, per feature, per value: linear weight + embedding[k]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then trained on all train)
K = 4
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 50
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
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters: biases[C], linear[C, d, 256], embed[C, d, 256, K]
    biases = rng.normal(0, 0.01, (C,)).astype(np.float32)
    linear = rng.normal(0, 0.01, (C, d, 256)).astype(np.float32)
    embed = rng.normal(0, 0.01, (C, d, 256, K)).astype(np.float32)

    # Adam moments
    m_b, v_b = np.zeros_like(biases), np.zeros_like(biases)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward pass
            scores = biases.reshape(1, C).repeat(B, axis=0)  # (B, C)
            sum_emb = np.zeros((B, C, K), dtype=np.float32)
            sum_emb_sq = np.zeros((B, C, K), dtype=np.float32)

            # Add linear and accumulate embeddings
            for j in range(d):
                v = xb[:, j]  # (B,)
                scores += linear[:, j, v].T  # (B, C)
                sum_emb += embed[:, j, v].transpose(1, 0, 2)  # (B, C, K)
                sum_emb_sq += (embed[:, j, v] ** 2).transpose(1, 0, 2)

            # Interaction term
            inter = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=2)  # (B, C)
            scores += inter

            # Softmax
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)  # (B, C)

            # Gradient of loss w.r.t. scores
            grad_scores = probs.copy()
            grad_scores[np.arange(B), yb] -= 1.0
            grad_scores /= B  # (B, C)

            # Backward: biases
            grad_b = grad_scores.sum(axis=0)  # (C,)

            # Backward: linear and embeddings
            grad_lin = np.zeros_like(linear)
            grad_emb = np.zeros_like(embed)

            for j in range(d):
                v = xb[:, j]  # (B,)
                # linear gradient: for each class, add grad_scores[:, c] to grad_lin[c, j, v]
                for c in range(C):
                    np.add.at(grad_lin[c, j], v, grad_scores[:, c])

                # embedding gradient: grad_emb[c, j, v, f] += grad_scores[b, c] * (sum_emb[b, c, f] - embed[c, j, v, f])
                # We have sum_emb[b, c, f] and embed[c, j, v, f]
                # Vectorized over batch and embedding dim:
                # For each class c, we need to add grad_scores[:, c][:, None] * (sum_emb[:, c, :] - embed[c, j, v, :])
                # But embed[c, j, v, :] depends on v per sample. We'll loop over classes and use np.add.at.
                for c in range(C):
                    # (B, K)
                    coeff = grad_scores[:, c:c+1] * (sum_emb[:, c, :] - embed[c, j, v])  # embed[c,j,v] is (B,K)
                    np.add.at(grad_emb[c, j], v, coeff)

            # L2 regularization
            grad_b += L2 * biases
            grad_lin += L2 * linear
            grad_emb += L2 * embed

            # Adam update
            t += 1
            # biases
            m_b = BETA1 * m_b + (1 - BETA1) * grad_b
            v_b = BETA2 * v_b + (1 - BETA2) * grad_b * grad_b
            m_b_hat = m_b / (1 - BETA1 ** t)
            v_b_hat = v_b / (1 - BETA2 ** t)
            biases -= LR * m_b_hat / (np.sqrt(v_b_hat) + EPS)

            # linear
            m_lin = BETA1 * m_lin + (1 - BETA1) * grad_lin
            v_lin = BETA2 * v_lin + (1 - BETA2) * grad_lin * grad_lin
            m_lin_hat = m_lin / (1 - BETA1 ** t)
            v_lin_hat = v_lin / (1 - BETA2 ** t)
            linear -= LR * m_lin_hat / (np.sqrt(v_lin_hat) + EPS)

            # embed
            m_emb = BETA1 * m_emb + (1 - BETA1) * grad_emb
            v_emb = BETA2 * v_emb + (1 - BETA2) * grad_emb * grad_emb
            m_emb_hat = m_emb / (1 - BETA1 ** t)
            v_emb_hat = v_emb / (1 - BETA2 ** t)
            embed -= LR * m_emb_hat / (np.sqrt(v_emb_hat) + EPS)

    # Write weights
    magic = 0x464D4C31  # 'FML1'
    header = struct.pack("<4i", magic, d, K, C)
    out = bytearray()
    out += header
    out += biases.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: one byte class index (argmax score).
 * Weights layout: magic, d, k, C; biases[C]; linear[C][d][256]; embed[C][d][256][k]. All float32 little-endian. */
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
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad dimensions\n"); return 3; }

    // Expected weight size: header(16) + biases(C) + linear(C*d*256) + embed(C*d*256*K) floats
    long expected_floats = (long)C + (long)C * d * 256 + (long)C * d * 256 * K;
    if (nw != 16 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *biases = (const float *)(hd + 4);
    const float *linear = biases + C;
    const float *embed = linear + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(C * sizeof(float));
    float *sum_emb = malloc(C * K * sizeof(float));
    float *sum_emb_sq = malloc(C * K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize scores with biases
        for (int c = 0; c < C; c++) scores[c] = biases[c];
        // Initialize embedding accumulators
        for (int c = 0; c < C; c++) {
            for (int f = 0; f < K; f++) {
                sum_emb[c * K + f] = 0.0f;
                sum_emb_sq[c * K + f] = 0.0f;
            }
        }

        // Process each feature
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            for (int c = 0; c < C; c++) {
                // Linear term
                scores[c] += linear[((long)c * d + j) * 256 + v];
                // Embedding term
                const float *e = embed + (((long)c * d + j) * 256 + v) * K;
                for (int f = 0; f < K; f++) {
                    float val = e[f];
                    sum_emb[c * K + f] += val;
                    sum_emb_sq[c * K + f] += val * val;
                }
            }
        }

        // Add interaction term
        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int f = 0; f < K; f++) {
                float s = sum_emb[c * K + f];
                inter += s * s - sum_emb_sq[c * K + f];
            }
            scores[c] += 0.5f * inter;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```