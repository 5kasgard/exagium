```hypothesis
We propose a Factorization Machine (FM) of degree 2 with a small latent dimension (k=4) for multi-class classification. The FM captures pairwise feature interactions which are important for digit recognition (e.g., strokes combining), while remaining computationally efficient (O(k*d) per class). On optdigits, the ordinal pixel counts have local correlations that linear models miss; FM should improve accuracy over label-linear. If the accuracy does not exceed label-linear's 0.9613 on dev, or if the inference cost is significantly higher, the approach fails.
```

```python
"""Factorization Machine (degree 2) for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Uses Adam, L2, minibatch.
Exports: magic, d, C, k, mean[d], std[d], w0[C], W[d][C], V[C][d][k] (all float32)."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000

# Hyperparameter grid for tuning split (last 20% of train.in)
K_GRID = [2, 4, 8]
LR_GRID = [0.01, 0.03]
L2_GRID = [1e-4, 1e-3]
TUNE_EPOCHS = 50


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_scores(X, w0, W, V):
    """X: (n, d) normalized. Returns (n, C) scores."""
    n, d = X.shape
    C = w0.shape[0]
    k = V.shape[2]
    scores = X @ W + w0  # (n, C)
    for c in range(C):
        for f in range(k):
            v = V[c, :, f]          # (d,)
            Xv = X @ v              # (n,)
            Xv2 = (X * X) @ (v * v) # (n,)
            scores[:, c] += 0.5 * (Xv * Xv - Xv2)
    return scores


def softmax_cross_entropy_grad(scores, y):
    """scores: (n, C), y: (n,) int. Returns gradient wrt scores: (n, C)."""
    n = scores.shape[0]
    max_s = scores.max(axis=1, keepdims=True)
    exp_s = np.exp(scores - max_s)
    probs = exp_s / exp_s.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n


def fm_gradients(X, y, w0, W, V):
    """Compute gradients of loss wrt w0, W, V."""
    n, d = X.shape
    C = w0.shape[0]
    k = V.shape[2]
    scores = fm_scores(X, w0, W, V)
    g_scores = softmax_cross_entropy_grad(scores, y)  # (n, C)

    # Gradients for w0 and W
    gw0 = g_scores.sum(axis=0)                     # (C,)
    gW = X.T @ g_scores                            # (d, C)

    # Gradients for V
    gV = np.zeros((C, d, k), dtype=np.float32)
    for c in range(C):
        gc = g_scores[:, c]                        # (n,)
        for f in range(k):
            v = V[c, :, f]                         # (d,)
            Xv = X @ v                             # (n,)
            # d/dV_{i,f,c} 0.5*( (sum_i v_i x_i)^2 - sum_i v_i^2 x_i^2 )
            # = x_i * (Xv - v_i x_i)
            # Vectorized: for each sample, Xv_scalar * X - v * X^2? Actually:
            # derivative wrt v_i: x_i * Xv - v_i * x_i^2
            # So for all i: X.T @ (gc * Xv) - (v * (X.T @ (gc * X)))? Let's do loops for clarity.
            # We'll compute per feature i:
            # gV[c, i, f] = sum_s gc[s] * (Xv[s] * X[s, i] - v[i] * X[s, i]**2)
            # = Xv.dot(gc * X[:, i]) - v[i] * (gc * X[:, i]**2).sum()
            # We can vectorize over i:
            gXv = gc * Xv                          # (n,)
            term1 = X.T @ gXv                      # (d,)
            term2 = v * (gc @ (X * X))             # (d,)
            gV[c, :, f] = term1 - term2
    return gw0, gW, gV


def train_fm(X, y, k, lr, l2, epochs, rng):
    n, d = X.shape
    C = int(y.max()) + 1
    # Initialize parameters
    w0 = np.zeros(C, dtype=np.float32)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    V = (rng.uniform(-1, 1, (C, d, k)) * math.sqrt(6.0 / (d * k))).astype(np.float32)

    params = [w0, W, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            gw0, gW, gV = fm_gradients(Xb, yb, w0, W, V)
            # Add L2 regularization
            gW += l2 * W
            gV += l2 * V
            grads = [gw0, gW, gV]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return w0, W, V


def evaluate(X, y, w0, W, V):
    scores = fm_scores(X, w0, W, V)
    pred = scores.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]

    # Read all training data
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_all = X_all.shape[0]

    # Split: last 20% for tuning (file order)
    tune_start = int(0.8 * n_all)
    X_train, y_train = X_all[:tune_start], y_all[:tune_start]
    X_tune, y_tune = X_all[tune_start:], y_all[tune_start:]

    # Compute mean/std on training split (first 80%)
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    def normalize(X):
        return (X.astype(np.float32) - mean) / std

    X_train_n = normalize(X_train)
    X_tune_n = normalize(X_tune)

    rng = np.random.default_rng(SEED)

    # Grid search on tuning split
    best_acc = -1
    best_params = None
    best_hp = None
    for k in K_GRID:
        for lr in LR_GRID:
            for l2 in L2_GRID:
                w0, W, V = train_fm(X_train_n, y_train, k, lr, l2, TUNE_EPOCHS, rng)
                acc = evaluate(X_tune_n, y_tune, w0, W, V)
                if acc > best_acc:
                    best_acc = acc
                    best_hp = (k, lr, l2)
                    best_params = (w0.copy(), W.copy(), V.copy())

    # Retrain on all data with best hyperparameters
    k, lr, l2 = best_hp
    X_all_n = normalize(X_all)
    w0, W, V = train_fm(X_all_n, y_all, k, lr, l2, MAX_EPOCHS, rng)

    # Write weights.bin
    # Magic: 0x464D3031 ("FM01" little-endian)
    magic = 0x464D3031
    out = struct.pack("<4i", magic, d, C, k)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += w0.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (degree 2) inference for label tasks.
 * ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x464D3031) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], k = hd[3];
    if (C < 1 || C > 256 || k < 1 || d < 1) { fprintf(stderr, "bad dims\n"); return 3; }

    // Expected size: 16 (header) + d*4 (mean) + d*4 (std) + C*4 (w0) + d*C*4 (W) + C*d*k*4 (V)
    long expected = 16L + 4L*d + 4L*d + 4L*C + 4L*d*C + 4L*C*d*k;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *w0   = std  + d;
    const float *W    = w0   + C;
    const float *V    = W    + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);
    float *Xv = malloc(sizeof(float) * k); // reused per class
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }
        // Linear part
        for (int c = 0; c < C; c++) scores[c] = w0[c];
        for (int j = 0; j < d; j++) {
            float xj = xnorm[j];
            for (int c = 0; c < C; c++) scores[c] += W[(long)j * C + c] * xj;
        }
        // Interaction part
        for (int c = 0; c < C; c++) {
            // For each factor f, compute sum_i v_{i,f,c} * x_i and sum_i v_{i,f,c}^2 * x_i^2
            for (int f = 0; f < k; f++) {
                float sum_vx = 0.0f;
                float sum_v2x2 = 0.0f;
                const float *Vcf = V + ((long)c * d * k) + f; // stride d*k
                for (int j = 0; j < d; j++) {
                    float v = Vcf[(long)j * k];
                    float xj = xnorm[j];
                    sum_vx += v * xj;
                    sum_v2x2 += v * v * xj * xj;
                }
                scores[c] += 0.5f * (sum_vx * sum_vx - sum_v2x2);
            }
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```