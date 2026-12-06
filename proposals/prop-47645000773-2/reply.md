```hypothesis
Family: label-fm (Factorization Machine). 
Why: Adult has 14 byte-valued features (mix of binned ordinal and categorical). A factorization machine captures pairwise feature interactions via low-rank embeddings, which is well-suited for tabular data where interactions matter (e.g., education × occupation). It adds only O(d * 256 * k) parameters (k=8) over a linear model, keeping inference fast (vectorized dot products). 
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds label-linear by >2×, the FM does not justify its complexity.
```

```python
"""label-fm: Factorization Machine for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x464D4C31, d, k, C; then per-class: w0, w[d][256], V[d][256][k] (float32)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
K = 8
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fm_forward(X, w0, w, V):
    # X: (B, d) uint8
    B, d = X.shape
    C = w0.shape[0]
    k = V.shape[3]
    scores = np.zeros((B, C), dtype=np.float32)
    for c in range(C):
        linear = w0[c] + np.sum(w[c, np.arange(d), X.T], axis=0)
        sum_V = np.zeros((B, k), dtype=np.float32)
        sum_V_sq = np.zeros((B, k), dtype=np.float32)
        for j in range(d):
            V_j = V[c, j, X[:, j]]
            sum_V += V_j
            sum_V_sq += V_j ** 2
        inter = 0.5 * np.sum(sum_V ** 2 - sum_V_sq, axis=1)
        scores[:, c] = linear + inter
    return scores

def fm_backward(X, y, dscores, w, V):
    # X: (B, d), y: (B,), dscores: (B, C) = probs - onehot(y)
    B, d = X.shape
    C = dscores.shape[1]
    k = V.shape[3]
    grad_w0 = np.zeros(C, dtype=np.float32)
    grad_w = np.zeros_like(w)
    grad_V = np.zeros_like(V)
    for c in range(C):
        dlin = dscores[:, c]
        din = dscores[:, c]
        grad_w0[c] = np.sum(dlin)
        # grad w
        for j in range(d):
            idx = X[:, j]
            grad_w[c, j] += np.bincount(idx, weights=dlin, minlength=256)
        # grad V
        S = np.zeros((B, k), dtype=np.float32)
        for j in range(d):
            S += V[c, j, X[:, j]]
        for j in range(d):
            V_j = V[c, j, X[:, j]]
            dV = (S - V_j) * din[:, None]
            for f in range(k):
                np.add.at(grad_V[c, j, :, f], X[:, j], dV[:, f])
    return grad_w0, grad_w, grad_V

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Initialize parameters
    w0 = np.zeros(C, dtype=np.float32)
    w = rng.normal(0, 0.01, (C, d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (C, d, 256, K)).astype(np.float32)

    # Adam state
    params = [w0, w, V]
    state_m = [np.zeros_like(p) for p in params]
    state_v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            scores = fm_forward(Xb, w0, w, V)
            # softmax
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            dscores = probs
            dscores[np.arange(len(yb)), yb] -= 1.0
            dscores /= len(yb)
            # gradients
            gw0, gw, gV = fm_backward(Xb, yb, dscores, w, V)
            # L2 regularization
            gw += L2 * w
            gV += L2 * V
            grads = [gw0, gw, gV]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state_m[i], state_v[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    for c in range(C):
        out += struct.pack("<f", w0[c])
        out += w[c].astype("<f4").tobytes()
        out += V[c].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: one byte class index (argmax score). */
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
    if (C < 1 || C > 256 || K < 1 || d < 1) { fprintf(stderr, "bad header\n"); return 3; }
    size_t expected = 16 + (size_t)C * (1 + (size_t)d * 256 + (size_t)d * 256 * K) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    // Allocate pointers for each class
    const float **w0 = malloc(C * sizeof(float*));
    const float ***w = malloc(C * sizeof(float**));
    const float ****V = malloc(C * sizeof(float***));
    for (int c = 0; c < C; c++) {
        w0[c] = p++; // single float
        w[c] = malloc(d * sizeof(float*));
        for (int j = 0; j < d; j++) {
            w[c][j] = p;
            p += 256;
        }
        V[c] = malloc(d * sizeof(float*));
        for (int j = 0; j < d; j++) {
            V[c][j] = malloc(256 * sizeof(float*));
            for (int v = 0; v < 256; v++) {
                V[c][j][v] = p;
                p += K;
            }
        }
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(K * sizeof(float));
    float *sum_V_sq = malloc(K * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            float linear = w0[c][0];
            memset(sum_V, 0, K * sizeof(float));
            memset(sum_V_sq, 0, K * sizeof(float));
            for (int j = 0; j < d; j++) {
                int v = xi[j];
                linear += w[c][j][v];
                for (int f = 0; f < K; f++) {
                    float val = V[c][j][v][f];
                    sum_V[f] += val;
                    sum_V_sq[f] += val * val;
                }
            }
            float inter = 0.0f;
            for (int f = 0; f < K; f++) inter += 0.5f * (sum_V[f] * sum_V[f] - sum_V_sq[f]);
            scores[c] = linear + inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```