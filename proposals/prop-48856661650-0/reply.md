```hypothesis
We propose label-lda: a Linear Discriminant Analysis classifier that projects the 64‑dim pixel counts onto a 9‑dim subspace maximizing class separation, then classifies by nearest centroid in that subspace. LDA is a classic strong baseline for optdigits, often reaching >96% accuracy with only a small matrix multiply (64×9) and a few distance calculations – comparable CPU cost to label-linear but with better discriminative power. We tune a single regularization parameter on the last 20% of the training data (file order) and then retrain on the full set. If dev accuracy falls below 0.95 the hypothesis fails.
```

```python
import json
import math
import struct
import sys

import numpy as np

# Fixed seed for any numpy randomness (though LDA is deterministic)
SEED = 1
# Regularization grid for tuning split
REG_GRID = [1e-4, 1e-3, 1e-2, 1e-1]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def lda_train(X, y, C, reg):
    """Return (mean, W, centroids) for LDA with given regularization.
    X: (n, d) float64, y: (n,) int, C: number of classes, reg: float.
    W: (d, k) float64 with k = min(C-1, d), centroids: (C, k) float64.
    """
    n, d = X.shape
    # Class means and overall mean
    class_means = np.zeros((C, d), dtype=np.float64)
    class_counts = np.zeros(C, dtype=np.int64)
    for c in range(C):
        mask = (y == c)
        class_counts[c] = mask.sum()
        if class_counts[c] > 0:
            class_means[c] = X[mask].mean(axis=0)
    overall_mean = X.mean(axis=0)

    # Within-class scatter Sw and between-class scatter Sb
    Sw = np.zeros((d, d), dtype=np.float64)
    for c in range(C):
        if class_counts[c] == 0:
            continue
        Xc = X[y == c] - class_means[c]
        Sw += Xc.T @ Xc
    Sb = np.zeros((d, d), dtype=np.float64)
    for c in range(C):
        if class_counts[c] == 0:
            continue
        diff = (class_means[c] - overall_mean).reshape(1, -1)
        Sb += class_counts[c] * (diff.T @ diff)

    # Regularize Sw
    Sw += reg * np.trace(Sw) / d * np.eye(d)

    # Solve generalized eigenvalue problem Sw^-1 Sb v = lambda v
    # via Cholesky: Sw = L L^T, then M = L^{-1} Sb L^{-T}
    L = np.linalg.cholesky(Sw)  # lower triangular
    Linv_Sb = np.linalg.solve(L, Sb)
    M = np.linalg.solve(L, Linv_Sb.T).T  # symmetric
    eigvals, eigvecs = np.linalg.eigh(M)  # ascending
    # Sort descending
    idx = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, idx]
    k = min(C - 1, d)
    eigvecs_k = eigvecs[:, :k]
    # Transform back: W = L^{-T} eigvecs_k
    W = np.linalg.solve(L.T, eigvecs_k)
    # Deterministic sign: make first element of each column non-negative
    for j in range(k):
        if W[0, j] < 0:
            W[:, j] *= -1

    # Projected centroids
    centered_means = class_means - overall_mean
    centroids = centered_means @ W  # (C, k)

    return overall_mean, W, centroids


def predict(X, mean, W, centroids):
    """Predict labels for X (n, d) using LDA model."""
    Xc = X - mean
    Y = Xc @ W  # (n, k)
    # Squared Euclidean distance to each centroid
    # centroids: (C, k) -> expand to (n, C, k)
    diff = Y[:, np.newaxis, :] - centroids[np.newaxis, :, :]  # (n, C, k)
    dist2 = np.sum(diff * diff, axis=2)  # (n, C)
    return np.argmin(dist2, axis=1).astype(np.int64)


def main():
    np.random.seed(SEED)
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]

    # Load data
    X_bytes = b"".join(records(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Tuning split: last 20% in file order
    n_tune = int(0.2 * n)
    n_train = n - n_tune
    X_train, y_train = X[:n_train], y[:n_train]
    X_tune, y_tune = X[n_train:], y[n_train:]

    best_reg = REG_GRID[0]
    best_acc = -1.0
    for reg in REG_GRID:
        mean, W, centroids = lda_train(X_train, y_train, C, reg)
        pred = predict(X_tune, mean, W, centroids)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_reg = reg

    # Retrain on full data with best_reg
    mean, W, centroids = lda_train(X, y, C, best_reg)

    # Convert to float32 for storage
    mean32 = mean.astype(np.float32)
    W32 = W.astype(np.float32)
    centroids32 = centroids.astype(np.float32)
    k = W32.shape[1]

    # Pack weights: magic, d, k, C; then mean, W (row-major), centroids
    magic = 0x4C444131  # "LDA1"
    header = struct.pack("<4i", magic, d, k, C)
    body = mean32.tobytes() + W32.tobytes() + centroids32.tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* LDA classifier for fixed-size byte items: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the class index (0..C-1).
 * Weights format: int32 magic(0x4C444131), d, k, C; float32 mean[d], W[d*k] (row-major), centroids[C*k]. */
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
    if (nw < 16 || hd[0] != 0x4C444131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d <= 0 || k <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16 + 4L * (d + (long)d * k + (long)C * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *W = mean + d;
    const float *centroids = W + (long)d * k;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_centered = malloc(sizeof(float) * d);
    float *proj = malloc(sizeof(float) * k);
    float *dists = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        // Center and convert to float
        for (int j = 0; j < d; j++) x_centered[j] = (float)xi[j] - mean[j];

        // Project: proj = W^T * x_centered
        for (int u = 0; u < k; u++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += x_centered[j] * W[(long)j * k + u];
            proj[u] = sum;
        }

        // Distances to centroids
        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            const float *cent = centroids + (long)c * k;
            for (int u = 0; u < k; u++) {
                float diff = proj[u] - cent[u];
                sum += diff * diff;
            }
            dists[c] = sum;
        }

        // Argmin
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (dists[c] < dists[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_centered); free(proj); free(dists);
    if (x) free(x);
    return 0;
}
```