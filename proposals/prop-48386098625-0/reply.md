```hypothesis
Family: label-poly2 (degree-2 polynomial features + multinomial logistic regression).
Why: optdigits pixels are ordinal 0..16; pairwise interactions capture stroke junctions and curves that a linear model misses.
The 64 features yield 2145 polynomial terms (bias + linear + quadratic), still tiny (2145×10 weights). Training with Adam on the tuning split (last 20%) to pick lr/L2, then retraining on all data, should beat label-linear's 0.9613 while keeping inference under 20k Ir/item (one dot product per class).
Failure indicator: dev accuracy ≤ 0.9613 or Ir/item > 20000.
```

```python
"""label-poly2: polynomial degree-2 features + multinomial logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x504F4C32, n_feat(64), n_poly(2145), n_class(10),
float32 inv_max[64], float32 W[n_poly][n_class] (row-major)."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000

# hyperparameter grid for tuning split
GRID = [
    {"lr": 0.01, "l2": 1e-4},
    {"lr": 0.03, "l2": 1e-4},
    {"lr": 0.01, "l2": 1e-3},
    {"lr": 0.03, "l2": 1e-3},
    {"lr": 0.003, "l2": 1e-4},
]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def poly_features(X, inv_max):
    """X: (n, 64) float32 in [0,1]. Returns (n, 2145) float32: [1, x_i, x_i*x_j (i<=j)]."""
    n = X.shape[0]
    # linear part: 64 features
    lin = X
    # quadratic part: 64*65/2 = 2080 features
    quad = np.empty((n, 2080), dtype=np.float32)
    idx = 0
    for i in range(64):
        for j in range(i, 64):
            quad[:, idx] = X[:, i] * X[:, j]
            idx += 1
    # bias + linear + quadratic
    return np.concatenate([np.ones((n, 1), dtype=np.float32), lin, quad], axis=1)


def train_lr(Z, y, C, lr, l2, epochs, batch, rng):
    n, d = Z.shape
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            scores = z @ W
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (z.T @ probs) / len(yy) + l2 * W
            t += 1
            m = beta1 * m + (1 - beta1) * grad
            v = beta2 * v + (1 - beta2) * (grad * grad)
            m_hat = m / (1 - beta1 ** t)
            v_hat = v / (1 - beta2 ** t)
            W -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return W


def accuracy(Z, y, W):
    pred = (Z @ W).argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # normalise by per-feature max (0..16 -> 0..1)
    max_vals = X.max(axis=0).astype(np.float32)
    max_vals[max_vals == 0] = 1.0
    inv_max = 1.0 / max_vals
    X_norm = (X.astype(np.float32) * inv_max)

    # split: first 80% train, last 20% tune (file order)
    split = int(0.8 * n)
    X_tr, X_tune = X_norm[:split], X_norm[split:]
    y_tr, y_tune = y[:split], y[split:]

    # polynomial features
    Z_tr = poly_features(X_tr, inv_max)
    Z_tune = poly_features(X_tune, inv_max)

    rng = np.random.default_rng(SEED)
    best_acc, best_W, best_hp = -1, None, None
    for hp in GRID:
        W = train_lr(Z_tr, y_tr, C, hp["lr"], hp["l2"],
                     min(MAX_EPOCHS, math.ceil(SAMPLES / split)), BATCH, rng)
        acc = accuracy(Z_tune, y_tune, W)
        if acc > best_acc:
            best_acc, best_W, best_hp = acc, W.copy(), hp

    # retrain on all data with best hyperparameters
    Z_all = poly_features(X_norm, inv_max)
    rng = np.random.default_rng(SEED)  # reset seed for determinism
    final_W = train_lr(Z_all, y, C, best_hp["lr"], best_hp["l2"],
                       min(MAX_EPOCHS, math.ceil(SAMPLES / n)), BATCH, rng)

    # write weights
    magic = 0x504F4C32
    n_feat = 64
    n_poly = 2145
    out = struct.pack("<4i", magic, n_feat, n_poly, C)
    out += inv_max.astype("<f4").tobytes()
    out += final_W.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (pixels 0..16). Output record: 1 byte (class 0..9).
 * Weights format: magic 0x504F4C32, n_feat(64), n_poly(2145), n_class(10),
 * float32 inv_max[64], float32 W[n_poly][n_class] (row-major). */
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
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], n_poly = hd[2], C = hd[3];
    if (n_feat != 64 || n_poly != 2145 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * n_feat + 4L * (long)n_poly * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *inv_max = (const float *)(hd + 4);
    const float *W = inv_max + n_feat;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * n_poly);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != n_feat) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, n_feat); return 3; }

        /* build polynomial features: [1, x_i, x_i*x_j (i<=j)] */
        feat[0] = 1.0f;
        for (int j = 0; j < n_feat; j++) {
            float v = xi[j] * inv_max[j];
            feat[1 + j] = v;
        }
        int idx = 1 + n_feat;
        for (int i1 = 0; i1 < n_feat; i1++) {
            float vi = feat[1 + i1];
            for (int i2 = i1; i2 < n_feat; i2++) {
                feat[idx++] = vi * feat[1 + i2];
            }
        }

        /* scores = feat @ W */
        for (int c = 0; c < C; c++) scores[c] = 0.0f;
        for (int f = 0; f < n_poly; f++) {
            float fv = feat[f];
            if (fv == 0.0f) continue;
            const float *w = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += fv * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```