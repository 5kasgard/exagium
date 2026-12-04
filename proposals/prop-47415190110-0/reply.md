```hypothesis
Family: label-poly2 (degree-2 polynomial classifier with explicit feature expansion).
Why: optdigits pixels are ordinal 0..16; pairwise products capture stroke intersections and curved interactions that a linear model misses, while staying far cheaper than trees or MLPs. The expansion (64 normalized + 2080 products = 2144 features) is small enough for fast inference.
Failure condition: dev accuracy ≤ 0.9613 (label-linear) or inference cost per item ≥ 2× label-linear.
```
```python
"""label-poly2: degree-2 polynomial classifier for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Expands each ordinal byte to z-scored value, then adds all pairwise products (i≤j).
Trains a linear model on the expanded features with Adam (fixed seed, deterministic).
Hyperparameters (LR, L2) chosen on last 20% of train.in (tuning split), then retrained on all train.
Weights format: magic 0x504F4C59, d, num_features, C; float32 mean[d], std[d], W[num_features*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
# hyperparameter grid for tuning split
LR_GRID = [1e-3, 3e-3, 1e-2]
L2_GRID = [1e-4, 1e-3, 1e-2]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def expand_features(X, mean, std):
    """X: (n, d) float32 normalized. Returns (n, d + d*(d+1)/2) float32."""
    n, d = X.shape
    nf = d + d * (d + 1) // 2
    Z = np.empty((n, nf), dtype=np.float32)
    Z[:, :d] = X
    col = d
    for i in range(d):
        xi = X[:, i]
        for j in range(i, d):
            Z[:, col] = xi * X[:, j]
            col += 1
    return Z


def train_linear(Z, y, C, lr, l2, rng, epochs, batch):
    n, k = Z.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            gW = z.T @ grad + l2 * W
            gb = grad.sum(0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b


def accuracy(Z, y, W, b):
    scores = Z @ W + b
    pred = scores.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    n = X_bytes.shape[0]

    # split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, X_te = X_bytes[:split], X_bytes[split:]
    y_tr, y_te = y[:split], y[split:]

    # compute normalization on training portion
    mean = X_tr.mean(axis=0).astype(np.float32)
    std = X_tr.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    def normalize(X):
        return ((X.astype(np.float32) - mean) / std)

    X_tr_n = normalize(X_tr)
    X_te_n = normalize(X_te)

    Z_tr = expand_features(X_tr_n, mean, std)
    Z_te = expand_features(X_te_n, mean, std)

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_lr = LR_GRID[0]
    best_l2 = L2_GRID[0]

    for lr in LR_GRID:
        for l2 in L2_GRID:
            W, b = train_linear(Z_tr, y_tr, C, lr, l2, rng,
                                min(MAX_EPOCHS, math.ceil(SAMPLES / split)), BATCH)
            acc = accuracy(Z_te, y_te, W, b)
            if acc > best_acc:
                best_acc = acc
                best_lr, best_l2 = lr, l2

    # retrain on full data with best hyperparameters
    mean_full = X_bytes.mean(axis=0).astype(np.float32)
    std_full = X_bytes.std(axis=0).astype(np.float32)
    std_full[std_full == 0] = 1.0
    X_full_n = ((X_bytes.astype(np.float32) - mean_full) / std_full)
    Z_full = expand_features(X_full_n, mean_full, std_full)

    rng = np.random.default_rng(SEED)
    W, b = train_linear(Z_full, y, C, best_lr, best_l2, rng,
                        min(MAX_EPOCHS, math.ceil(SAMPLES / n)), BATCH)

    nf = Z_full.shape[1]
    # write weights
    magic = 0x504F4C59  # "POLY"
    out = struct.pack("<4I", magic, d, nf, C)
    out += mean_full.astype("<f4").tobytes()
    out += std_full.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (pixel counts). Output record: 1 byte (class 0..9).
 * Weights format: magic 0x504F4C59, d, num_features, C; float32 mean[d], std[d], W[num_features*C], b[C].
 * Features: first d normalized pixels, then all pairwise products (i<=j) in row-major order. */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x504F4C59) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], nf = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected = 16L + 4L * d + 4L * d + 4L * nf * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *W    = std + d;
    const float *b    = W + (long)nf * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * nf);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalized pixels
        for (int j = 0; j < d; j++) {
            feat[j] = (xi[j] - mean[j]) / std[j];
        }
        // pairwise products i<=j
        int col = d;
        for (int ii = 0; ii < d; ii++) {
            float xi_val = feat[ii];
            for (int jj = ii; jj < d; jj++) {
                feat[col++] = xi_val * feat[jj];
            }
        }
        // linear scores
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < nf; f++) {
            float fv = feat[f];
            const float *wf = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += fv * wf[c];
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(feat); free(scores);
    return 0;
}
```