```hypothesis
We propose a factorization machine (FM) with per-class embeddings (K=4) to capture pairwise feature interactions. The adult dataset has known interactions (e.g., education–occupation, marital-status–relationship) that a linear model misses; a low-rank FM adds these with minimal parameter overhead. Training uses Adam with L2 regularization on all weights, deterministic seed, and the same epoch schedule as label-linear. If dev accuracy does not exceed label-linear (0.8524) by at least 0.002, the model is not justified.
```

```python
"""Factorization Machine for tabular label tasks: per-class linear weights + per-class embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy+stdlib only.
Weights format: int32 magic 0x464D4C31, d, K, C; float32 W_lin[d*256*C], V[d*256*C*K], bias[C]."""
import json, math, struct, sys

import numpy as np

K = 4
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
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    # Parameters: W_lin[d, 256, C], V[d, 256, C, K], bias[C]
    W_lin = np.zeros((d, 256, C), np.float32)
    V = (rng.normal(0, 0.01, (d, 256, C, K)) * math.sqrt(2.0 / K)).astype(np.float32)
    bias = np.zeros(C, np.float32)

    params = [W_lin, V, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)

            # Forward pass
            # Linear part: (B, C)
            lin = np.zeros((B, C), np.float32)
            for j in range(d):
                lin += W_lin[j, xb[:, j], :]

            # Interaction part using (sum v)^2 - sum v^2
            inter = np.zeros((B, C), np.float32)
            # We need per-class sum of embeddings and sum of squares
            for c in range(C):
                s_vec = np.zeros((B, K), np.float32)
                sq_vec = np.zeros((B, K), np.float32)
                for j in range(d):
                    v = V[j, xb[:, j], c, :]   # (B, K)
                    s_vec += v
                    sq_vec += v * v
                inter[:, c] = 0.5 * np.sum(s_vec * s_vec - sq_vec, axis=1)

            scores = lin + inter + bias   # (B, C)

            # Softmax cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = (probs / B).astype(np.float32)   # (B, C)

            # Gradients
            grad_W_lin = np.zeros_like(W_lin)
            grad_V = np.zeros_like(V)
            grad_bias = np.zeros_like(bias)

            # Bias gradient
            grad_bias += grad_scores.sum(axis=0)

            # Linear gradient
            for j in range(d):
                # For each feature j, we scatter-add grad_scores[:, c] to grad_W_lin[j, xb[:, j], c]
                # Vectorized using np.add.at
                for c in range(C):
                    np.add.at(grad_W_lin[j, :, c], xb[:, j], grad_scores[:, c])

            # Embedding gradient
            # For each class c, compute s_vec for the batch, then grad_V = grad_scores[:, c] * (s_vec - v)
            for c in range(C):
                s_vec = np.zeros((B, K), np.float32)
                for j in range(d):
                    s_vec += V[j, xb[:, j], c, :]
                for j in range(d):
                    v = V[j, xb[:, j], c, :]   # (B, K)
                    g = grad_scores[:, c, np.newaxis] * (s_vec - v)   # (B, K)
                    # scatter-add g into grad_V[j, xb[:, j], c, :]
                    for k in range(K):
                        np.add.at(grad_V[j, :, c, k], xb[:, j], g[:, k])

            # Add L2 regularization
            grad_W_lin += L2 * W_lin
            grad_V += L2 * V
            grad_bias += L2 * bias

            grads = [grad_W_lin, grad_V, grad_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Write weights.bin
    magic = 0x464D4C31  # 'FML1'
    header = struct.pack("<4i", magic, d, K, C)
    out = header
    out += W_lin.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class index (argmax).
 * Weights format: int32 magic 0x464D4C31, d, K, C; float32 W_lin[d*256*C], V[d*256*C*K], bias[C]. */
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
    if (C < 1 || C > 256 || K < 1 || K > 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = (long)d * 256 * C * (1 + K) + C;
    if (nw != 16 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_lin = (const float *)(hd + 4);
    const float *V = W_lin + (long)d * 256 * C;
    const float *bias = V + (long)d * 256 * C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *s_vec = malloc(sizeof(float) * K);
    float *sq_vec = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *w = W_lin + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }

        // Interaction part
        for (int c = 0; c < C; c++) {
            for (int kk = 0; kk < K; kk++) { s_vec[kk] = 0.0f; sq_vec[kk] = 0.0f; }
            for (int j = 0; j < d; j++) {
                const float *v = V + (((long)j * 256 + xi[j]) * C + c) * K;
                for (int kk = 0; kk < K; kk++) {
                    float val = v[kk];
                    s_vec[kk] += val;
                    sq_vec[kk] += val * val;
                }
            }
            float inter = 0.0f;
            for (int kk = 0; kk < K; kk++) inter += s_vec[kk] * s_vec[kk] - sq_vec[kk];
            scores[c] += 0.5f * inter;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(scores); free(s_vec); free(sq_vec);
    return 0;
}
```