```hypothesis
We propose "label-rbf", a radial basis function network with centers learned by k-means and a linear output layer trained via ridge regression. The 64 ordinal pixel features (0..16) are well-suited for Euclidean distance, and a small set of centers can capture non-linear boundaries efficiently. Inference requires only distance computations to ~100 centers and a small matrix multiply, which should be faster than label-gbdt (41743 Ir/item) while exceeding its 0.9791 dev accuracy. If dev accuracy does not exceed 0.9791, the hypothesis fails.
```
```python
"""label-rbf: Radial Basis Function network for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic, d, K, C, gamma, mean[d], std[d], centers[K][d], weights[K][C], biases[C] (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

SEED = 1
RNG = np.random.default_rng(SEED)
LAMBDA = 1e-4
K_CANDIDATES = [50, 100, 200]
GAMMA_CANDIDATES = [0.1, 0.5, 1.0, 2.0]
KMEANS_MAX_ITER = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, K, rng):
    n, d = X.shape
    idx = rng.choice(n, K, replace=False)
    centers = X[idx].copy()
    for _ in range(KMEANS_MAX_ITER):
        dists = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        assign = dists.argmin(axis=1)
        new_centers = np.zeros_like(centers)
        counts = np.zeros(K, dtype=int)
        for i in range(n):
            c = assign[i]
            new_centers[c] += X[i]
            counts[c] += 1
        for c in range(K):
            if counts[c] > 0:
                new_centers[c] /= counts[c]
            else:
                new_centers[c] = centers[c]
        if np.allclose(centers, new_centers):
            break
        centers = new_centers
    return centers


def rbf_features(X, centers, gamma):
    n, d = X.shape
    K = centers.shape[0]
    Phi = np.empty((n, K), dtype=np.float32)
    for i in range(K):
        diff = X - centers[i]
        dist2 = (diff * diff).sum(axis=1)
        Phi[:, i] = np.exp(-gamma * dist2)
    return Phi


def train_ridge(Phi, Y, lam):
    n, K = Phi.shape
    C = Y.shape[1]
    Phi1 = np.hstack([Phi, np.ones((n, 1), dtype=np.float32)])
    A = Phi1.T @ Phi1
    A[np.diag_indices_from(A)] += lam
    B = Phi1.T @ Y
    W = np.linalg.solve(A, B)
    return W[:-1], W[-1]  # weights (K, C), biases (C)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    C = card["classes"]

    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std

    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    X_train, y_train = X_norm[train_idx], y[train_idx]
    X_tune, y_tune = X_norm[tune_idx], y[tune_idx]

    Y_train = np.eye(C, dtype=np.float32)[y_train]
    Y_tune = np.eye(C, dtype=np.float32)[y_tune]

    best_acc = -1
    best_K = K_CANDIDATES[0]
    best_gamma = GAMMA_CANDIDATES[0]
    best_centers = None
    best_weights = None
    best_biases = None

    for K in K_CANDIDATES:
        centers = kmeans(X_train, K, RNG)
        for gamma in GAMMA_CANDIDATES:
            Phi_train = rbf_features(X_train, centers, gamma)
            weights, biases = train_ridge(Phi_train, Y_train, LAMBDA)
            Phi_tune = rbf_features(X_tune, centers, gamma)
            scores = Phi_tune @ weights + biases
            pred = scores.argmax(axis=1)
            acc = (pred == y_tune).mean()
            if acc > best_acc:
                best_acc = acc
                best_K = K
                best_gamma = gamma
                best_centers = centers.copy()
                best_weights = weights.copy()
                best_biases = biases.copy()

    # Retrain on all data with best hyperparameters
    centers = kmeans(X_norm, best_K, RNG)
    Phi_all = rbf_features(X_norm, centers, best_gamma)
    Y_all = np.eye(C, dtype=np.float32)[y]
    weights, biases = train_ridge(Phi_all, Y_all, LAMBDA)

    # Pack weights.bin
    magic = 0x5242464E  # 'NRBF'
    header = struct.pack("<4if", magic, d, best_K, C, best_gamma)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        centers.astype("<f4").tobytes() +
        weights.astype("<f4").tobytes() +
        biases.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-rbf inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index). */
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wbuf;
    if (hdr[0] != 0x5242464E) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], K = hdr[2], C = hdr[3];
    float gamma = *(float *)(hdr + 4);
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t exp_floats = 2 * d + (size_t)K * d + (size_t)K * C + C;
    if (nw != 20 + 4 * exp_floats) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *fptr = (float *)(wbuf + 20);
    float *mean = fptr; fptr += d;
    float *std = fptr; fptr += d;
    float *centers = fptr; fptr += (size_t)K * d;
    float *weights = fptr; fptr += (size_t)K * C;
    float *biases = fptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *phi = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];
        for (int c = 0; c < K; c++) {
            float dist2 = 0.0f;
            const float *cen = centers + (size_t)c * d;
            for (int j = 0; j < d; j++) {
                float diff = norm[j] - cen[j];
                dist2 += diff * diff;
            }
            phi[c] = expf(-gamma * dist2);
        }
        for (int c = 0; c < C; c++) scores[c] = biases[c];
        for (int r = 0; r < K; r++) {
            const float *w = weights + (size_t)r * C;
            float ph = phi[r];
            for (int c = 0; c < C; c++) scores[c] += ph * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```