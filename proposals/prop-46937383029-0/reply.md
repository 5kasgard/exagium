```hypothesis
Family: label-lda (Linear Discriminant Analysis with shrinkage regularization).
Why: LDA is a classic generative model for multi-class classification, known to perform well on the UCI optdigits dataset. It assumes Gaussian class-conditional densities with a shared covariance matrix, yielding linear decision boundaries. With shrinkage, it handles the small sample size (2867) relative to features (64) robustly. Training is deterministic (closed-form with fixed regularization grid search on the tuning split) and fast (O(d³) inversion, d=64). Inference is a single 64×10 matrix-vector multiply plus bias, extremely low cost.
Failure: If dev accuracy does not exceed label-linear (0.9613) or if inference cost per item is higher than label-linear.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]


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
    tune_size = int(0.2 * n)
    idx = np.arange(n)
    # last 20% in file order
    tune_idx = idx[-tune_size:]
    train_idx = idx[:-tune_size]

    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    best_acc = -1.0
    best_lambda = LAMBDAS[0]
    best_W = None
    best_b = None

    for lam in LAMBDAS:
        # Standardize on training portion
        mean = X_train.mean(axis=0).astype(np.float64)
        std = X_train.std(axis=0).astype(np.float64)
        std[std == 0] = 1.0

        X_train_std = (X_train - mean) / std
        X_tune_std = (X_tune - mean) / std

        # Class means
        class_means = np.zeros((C, d), dtype=np.float64)
        priors = np.zeros(C, dtype=np.float64)
        for c in range(C):
            mask = (y_train == c)
            priors[c] = mask.mean()
            class_means[c] = X_train_std[mask].mean(axis=0)

        # Pooled covariance with shrinkage
        centered = X_train_std - class_means[y_train]
        cov = (centered.T @ centered) / (len(X_train) - C)
        cov += lam * np.eye(d)

        try:
            inv_cov = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            continue

        # Weights and biases for standardized features
        W_std = class_means @ inv_cov  # C x d
        b_std = -0.5 * np.sum(class_means @ inv_cov * class_means, axis=1) + np.log(priors + 1e-12)

        # Convert to operate on raw features
        W_raw = W_std / std  # broadcast over rows
        b_raw = b_std - (mean / std) @ W_std.T

        # Evaluate on tune set
        scores = X_tune_std @ W_std.T + b_std
        preds = scores.argmax(axis=1)
        acc = (preds == y_tune).mean()

        if acc > best_acc:
            best_acc = acc
            best_lambda = lam
            best_W = W_raw.astype(np.float32)
            best_b = b_raw.astype(np.float32)

    # Retrain on full data with best lambda
    mean = X.mean(axis=0).astype(np.float64)
    std = X.std(axis=0).astype(np.float64)
    std[std == 0] = 1.0
    X_std = (X - mean) / std

    class_means = np.zeros((C, d), dtype=np.float64)
    priors = np.zeros(C, dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        priors[c] = mask.mean()
        class_means[c] = X_std[mask].mean(axis=0)

    centered = X_std - class_means[y]
    cov = (centered.T @ centered) / (n - C)
    cov += best_lambda * np.eye(d)
    inv_cov = np.linalg.inv(cov)

    W_std = class_means @ inv_cov
    b_std = -0.5 * np.sum(class_means @ inv_cov * class_means, axis=1) + np.log(priors + 1e-12)

    W_raw = (W_std / std).astype(np.float32)
    b_raw = (b_std - (mean / std) @ W_std.T).astype(np.float32)

    # Write weights.bin: magic, d, C, W[C][d], b[C]
    magic = 0x4C444131  # "LDA1"
    header = struct.pack("<3i", magic, d, C)
    out = header + best_W.tobytes() + best_b.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Linear Discriminant Analysis inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes (pixel values 0..16); output is one byte, the argmax class. */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 12 || hd[0] != 0x4C444131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d < 1) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 12L + 4L * C * d + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *W = (const float *)(hd + 3);
    const float *b = W + (long)C * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < d; j++) {
            float xv = (float)xi[j];
            for (int c = 0; c < C; c++) scores[c] += xv * W[(long)c * d + j];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```