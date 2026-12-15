```hypothesis
Family: label-lda (Linear Discriminant Analysis with feature standardization and regularization).
Why: LDA is a classic generative linear classifier that often matches or beats logistic regression on small, well-behaved datasets like optdigits (Gaussian-like pixel counts). It has a closed-form solution (deterministic), is extremely fast at inference (one matrix-vector multiply), and the regularization strength can be tuned on the held-out 20% tuning split. The model stores only mean, std, weight matrix, and bias (tiny weights file).
Failure signal: If dev accuracy is ≤ 0.9613 (label-linear) or inference cost exceeds label-linear, the family does not improve on the baseline.
```

```python
"""label-lda train.py: Linear Discriminant Analysis with per-feature standardization.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic, single-threaded, stdlib+numpy only. Tunes L2 regularization on last 20% of train.in."""
import json, math, struct, sys

import numpy as np

SEED = 1
LAMBDA_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_lda(X, y, C, reg):
    """X: (n, d) float32 already standardized. Returns W (d, C), b (C)."""
    n, d = X.shape
    priors = np.bincount(y, minlength=C).astype(np.float64) / n
    means = np.zeros((C, d), dtype=np.float64)
    for c in range(C):
        means[c] = X[y == c].mean(axis=0)
    # pooled covariance
    Sigma = np.zeros((d, d), dtype=np.float64)
    for c in range(C):
        Xc = X[y == c] - means[c]
        Sigma += Xc.T @ Xc
    Sigma /= (n - C)
    Sigma += reg * np.eye(d, dtype=np.float64)
    # discriminant: delta_c(x) = x^T Sigma^{-1} mu_c - 0.5 mu_c^T Sigma^{-1} mu_c + log prior_c
    Sigma_inv = np.linalg.inv(Sigma)
    W = (Sigma_inv @ means.T).astype(np.float32)          # (d, C)
    quad = 0.5 * np.diag(means @ Sigma_inv @ means.T)     # (C,)
    b = (-quad + np.log(priors)).astype(np.float32)
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # split: last 20% for tuning
    n_tune = int(0.2 * n)
    idx_train = np.arange(n - n_tune)
    idx_tune = np.arange(n - n_tune, n)
    X_train, y_train = X[idx_train], y[idx_train]
    X_tune, y_tune = X[idx_tune], y[idx_tune]

    # compute standardization on full training set (for final model) and on train split (for tuning)
    # We'll standardize per feature using mean/std from the current training subset.
    def standardize(X_sub):
        mean = X_sub.mean(axis=0).astype(np.float32)
        std = X_sub.std(axis=0).astype(np.float32)
        std[std == 0] = 1.0
        return (X_sub.astype(np.float32) - mean) / std, mean, std

    best_acc = -1.0
    best_reg = LAMBDA_GRID[0]
    best_W = best_b = best_mean = best_std = None

    for reg in LAMBDA_GRID:
        X_tr_std, mean_tr, std_tr = standardize(X_train)
        W, b = train_lda(X_tr_std, y_train, C, reg)
        # evaluate on tuning set
        X_te_std = (X_tune.astype(np.float32) - mean_tr) / std_tr
        scores = X_te_std @ W + b
        pred = scores.argmax(axis=1)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_reg = reg
            best_W, best_b = W, b
            best_mean, best_std = mean_tr, std_tr

    # retrain on full data with best_reg
    X_full_std, mean_full, std_full = standardize(X)
    W_full, b_full = train_lda(X_full_std, y, C, best_reg)

    # write weights.bin: magic, d, C, mean[d], std[d], W[d*C], b[C] (all float32 little-endian)
    magic = 0x4C444131  # "LDA1"
    header = struct.pack("<3i", magic, d, C)
    out = header + best_mean.tobytes() + best_std.tobytes() + best_W.tobytes() + best_b.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-lda infer.c: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class (argmax).
 * Weights format: int32 magic(0x4C444131), d, C; float32 mean[d], std[d], W[d*C] (row-major), b[C]. */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 12 || hd[0] != 0x4C444131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 12 + (size_t)d * 4 * 2 + (size_t)d * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(wbuf + 12);
    const float *std  = mean + d;
    const float *W    = std + d;
    const float *b    = W + (size_t)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < d; j++) {
            float xj = (xi[j] - mean[j]) / std[j];
            const float *wcol = W + j;  // stride d
            for (int c = 0; c < C; c++) scores[c] += xj * wcol[c * d];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```