```hypothesis
We propose a Factorization Machine (FM) with class-specific embeddings of dimension 4. The Adult dataset has 14 mixed ordinal/categorical features; pairwise interactions (e.g., education × occupation) are known to boost accuracy. An FM captures these with O(d·k) parameters per class, keeping inference fast (vector sums + dot products). It should surpass label-linear (0.8524) by modeling interactions, while staying well below label-gbdt's cost (7570 Ir/item). If it fails to beat label-linear, it suggests either the embedding dimension is too small or the interactions are not sufficiently predictive for this task.
```

```python
"""Factorization Machine family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Model: per-class bias, linear weights, and embeddings (dim k=4) for each feature value (0-255).
Score_c = bias_c + sum_j W_c[j][x_j] + 0.5 * sum_l( (sum_j V_c[j][x_j][l])^2 - sum_j V_c[j][x_j][l]^2 )
Trained with Adam (lr=0.01, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)))."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100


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
    rng = np.random.default_rng(SEED)

    # Parameters: bias[C], W[C, d, 256], V[C, d, 256, K]
    bias = np.zeros(C, np.float32)
    W = np.zeros((C, d, 256), np.float32)
    V = (rng.normal(0, 0.01, (C, d, 256, K))).astype(np.float32)

    params = [bias, W, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d) uint8
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward pass: compute scores for both classes (C, B)
            scores = np.zeros((C, B), np.float32)
            for c in range(C):
                # Linear term
                lin = bias[c] + np.sum(W[c, np.arange(d), xb.T], axis=0)  # (B,)
                # FM interaction term
                sum_v = np.zeros((B, K), np.float32)
                sum_v2 = np.zeros((B, K), np.float32)
                for j in range(d):
                    v = V[c, j, xb[:, j], :]      # (B, K)
                    sum_v += v
                    sum_v2 += v * v
                inter = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)  # (B,)
                scores[c] = lin + inter

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=0, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=0, keepdims=True)  # (C, B)
            probs[yb, np.arange(B)] -= 1.0
            grads_out = probs / B  # (C, B)

            # Gradients
            g_bias = np.zeros_like(bias)
            g_W = np.zeros_like(W)
            g_V = np.zeros_like(V)

            for c in range(C):
                g_bias[c] = grads_out[c].sum()
                # Linear weights gradient
                for j in range(d):
                    np.add.at(g_W[c, j], xb[:, j], grads_out[c])
                # Embedding gradients
                # For each feature j, we need d/dV: grads_out[c][b] * (sum_v[b] - V[c,j,xb[b,j],:])
                # We can loop over j
                for j in range(d):
                    v = V[c, j, xb[:, j], :]           # (B, K)
                    # sum_v for this class (already computed per class, but we can recompute or store)
                    # Recompute sum_v per class for this batch (cheap, d=14, K=4)
                    sum_v_c = np.zeros((B, K), np.float32)
                    for jj in range(d):
                        sum_v_c += V[c, jj, xb[:, jj], :]
                    # Gradient for V[c,j,xb[:,j],:] += grads_out[c][:,None] * (sum_v_c - v)
                    grad_v = grads_out[c][:, None] * (sum_v_c - v)  # (B, K)
                    np.add.at(g_V[c, j], xb[:, j], grad_v)

            grads = [g_bias, g_W, g_V]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8) + LR * L2 * p

    # Write weights.bin: magic, d, K, C, then bias, W, V (all float32 little-endian)
    magic = 0x464D4C31  # 'FML1'
    expected_size = 16 + 4 * (C + C * d * 256 + C * d * 256 * K)
    out = struct.pack("<4i", magic, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    assert len(out) == expected_size
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights format: magic(0x464D4C31), d, K, C (int32); then bias[C], W[C][d][256], V[C][d][256][K] (float32). */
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
    long expected = 16L + 4L * (C + (long)C * d * 256 + (long)C * d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *W = bias + C;
    const float *V = W + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float scores[2]; // C <= 2 for this task, but keep generic up to 256
        for (int c = 0; c < C; c++) scores[c] = bias[c];

        // Linear term
        for (int c = 0; c < C; c++) {
            for (int j = 0; j < d; j++) {
                scores[c] += W[((long)c * d + j) * 256 + xi[j]];
            }
        }

        // FM interaction term per class
        for (int c = 0; c < C; c++) {
            float sum_v[16]; // K <= 16, we can use fixed small array
            float sum_v2[16];
            for (int l = 0; l < K; l++) { sum_v[l] = 0.0f; sum_v2[l] = 0.0f; }
            for (int j = 0; j < d; j++) {
                const float *v = V + (((long)c * d + j) * 256 + xi[j]) * K;
                for (int l = 0; l < K; l++) {
                    float val = v[l];
                    sum_v[l] += val;
                    sum_v2[l] += val * val;
                }
            }
            float inter = 0.0f;
            for (int l = 0; l < K; l++) {
                inter += sum_v[l] * sum_v[l] - sum_v2[l];
            }
            scores[c] += 0.5f * inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```