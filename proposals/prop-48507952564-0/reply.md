```hypothesis
Family: label-rbf (Radial Basis Function network with learned centers and ridge output).
Why: RBF networks give non-linear decision boundaries with few centers, ideal for 64D optdigits.
Inference is O(M*d) with M≈32–64, faster than k-NN and competitive with small MLPs.
Failure: dev accuracy < 0.9613 (label-linear) or Ir/item > 9000 (label-mlp16).
```

```python
"""label-rbf: Radial Basis Function network for fixed-size byte items.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy.
Hyperparameters chosen on last 20% of train (file order), then trained on all.
Exports: magic 0x52424631, d, M, C; float32 mean[d], std[d], centers[M][d], sigma, W_out[C][M], b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
RNG = np.random.default_rng(SEED)
# Hyperparameter grid for tuning split
M_GRID = [16, 32, 48, 64]
SIGMA_GRID = [0.5, 1.0, 2.0, "median"]
L2 = 1e-3
KMEANS_ITER = 20


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, M, rng):
    """Lloyd's algorithm, returns centers (M, d)."""
    n, d = X.shape
    # k-means++ init
    centers = np.empty((M, d), dtype=np.float32)
    idx = rng.integers(n)
    centers[0] = X[idx]
    for m in range(1, M):
        dist2 = np.min(np.sum((X[:, None, :] - centers[:m]) ** 2, axis=2), axis=1)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centers[m] = X[idx]
    # Lloyd iterations
    for _ in range(KMEANS_ITER):
        dist2 = np.sum((X[:, None, :] - centers) ** 2, axis=2)
        assign = np.argmin(dist2, axis=1)
        new_centers = np.zeros_like(centers)
        counts = np.zeros(M, dtype=np.int32)
        for i in range(n):
            c = assign[i]
            new_centers[c] += X[i]
            counts[c] += 1
        for m in range(M):
            if counts[m]:
                centers[m] = new_centers[m] / counts[m]
            else:
                # reassign empty cluster to random point
                centers[m] = X[rng.integers(n)]
    return centers


def rbf_features(X, centers, sigma):
    """Compute exp(-||x-c||^2 / (2*sigma^2)) for each center."""
    # X: (n, d), centers: (M, d) -> (n, M)
    n, d = X.shape
    M = centers.shape[0]
    # Use broadcasting carefully to avoid huge memory; loop over centers
    Phi = np.empty((n, M), dtype=np.float32)
    denom = 2.0 * sigma * sigma
    for m in range(M):
        diff = X - centers[m]
        dist2 = np.sum(diff * diff, axis=1)
        Phi[:, m] = np.exp(-dist2 / denom)
    return Phi


def ridge_fit(Phi, y, C, l2):
    """Phi: (n, M), y: (n,) int -> W_out (C, M), b (C)."""
    n, M = Phi.shape
    # One-hot encode y
    Y = np.zeros((n, C), dtype=np.float32)
    Y[np.arange(n), y] = 1.0
    # Solve (Phi^T Phi + l2 I) W = Phi^T Y  for W (M, C)
    A = Phi.T @ Phi + l2 * np.eye(M, dtype=np.float32)
    B = Phi.T @ Y
    W = np.linalg.solve(A, B)  # (M, C)
    # Bias is mean residual? Actually we can include bias by adding a column of 1s to Phi.
    # Simpler: learn bias separately as mean of (Y - Phi @ W)
    b = (Y - Phi @ W).mean(axis=0).astype(np.float32)
    return W.T.astype(np.float32), b  # W_out (C, M), b (C)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X_bytes.shape[0]

    # Normalize per pixel (z-score) on all training data (for final training) but for tuning we use only train portion.
    # We'll split first, compute stats on train portion, apply to both.
    split = int(0.8 * n)
    idx = np.arange(n)
    train_idx, tune_idx = idx[:split], idx[split:]

    X_train = X_bytes[train_idx].astype(np.float32)
    y_train = y[train_idx]
    X_tune = X_bytes[tune_idx].astype(np.float32)
    y_tune = y[tune_idx]

    # Per-pixel mean/std on train portion
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0
    X_train_n = (X_train - mean) / std
    X_tune_n = (X_tune - mean) / std

    best_acc = -1.0
    best_M = M_GRID[0]
    best_sigma = SIGMA_GRID[0]
    best_centers = None
    best_W = None
    best_b = None

    for M in M_GRID:
        centers = kmeans(X_train_n, M, RNG)
        # Determine sigma candidates
        sigmas = []
        for s in SIGMA_GRID:
            if s == "median":
                # median pairwise distance between centers
                pdist = np.sqrt(np.sum((centers[:, None, :] - centers[None, :, :]) ** 2, axis=2))
                np.fill_diagonal(pdist, np.inf)
                sigmas.append(float(np.median(pdist)))
            else:
                sigmas.append(float(s))
        for sigma in sigmas:
            Phi_train = rbf_features(X_train_n, centers, sigma)
            W_out, b = ridge_fit(Phi_train, y_train, C, L2)
            Phi_tune = rbf_features(X_tune_n, centers, sigma)
            scores = Phi_tune @ W_out.T + b
            pred = np.argmax(scores, axis=1)
            acc = (pred == y_tune).mean()
            if acc > best_acc:
                best_acc = acc
                best_M = M
                best_sigma = sigma
                best_centers = centers.copy()
                best_W = W_out.copy()
                best_b = b.copy()

    # Retrain on full data with best hyperparameters
    X_all = X_bytes.astype(np.float32)
    y_all = y
    mean_all = X_all.mean(axis=0)
    std_all = X_all.std(axis=0)
    std_all[std_all == 0] = 1.0
    X_all_n = (X_all - mean_all) / std_all
    centers = kmeans(X_all_n, best_M, RNG)
    Phi_all = rbf_features(X_all_n, centers, best_sigma)
    W_out, b = ridge_fit(Phi_all, y_all, C, L2)

    # Pack weights
    # magic, d, M, C
    header = struct.pack("<4i", 0x52424631, d, best_M, C)
    # mean[d], std[d]
    body = mean_all.astype("<f4").tobytes() + std_all.astype("<f4").tobytes()
    # centers[M][d]
    body += centers.astype("<f4").tobytes()
    # sigma
    body += struct.pack("<f", best_sigma)
    # W_out[C][M], b[C]
    body += W_out.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-rbf inference: ./infer weights.bin in.rec N
 * Input record: d bytes (uint8). Output record: 1 byte class index.
 * Weights format (little-endian):
 *   int32 magic=0x52424631, d, M, C
 *   float32 mean[d], std[d]
 *   float32 centers[M][d]
 *   float32 sigma
 *   float32 W_out[C][M]
 *   float32 b[C] */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x52424631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], M = hd[2], C = hd[3];
    if (d <= 0 || M <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }

    float *ptr = (float *)(hd + 4);
    float *mean = ptr; ptr += d;
    float *std  = ptr; ptr += d;
    float *centers = ptr; ptr += (long)M * d;
    float sigma = *ptr++;
    float *W_out = ptr; ptr += (long)C * M;
    float *b = ptr;

    long expected = 16 + 4L * (2L * d + (long)M * d + 1 + (long)C * M + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *phi = malloc(sizeof(float) * M);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];
        // RBF features
        float denom = 2.0f * sigma * sigma;
        for (int m = 0; m < M; m++) {
            float dist2 = 0.0f;
            const float *c = centers + (long)m * d;
            for (int j = 0; j < d; j++) {
                float diff = xn[j] - c[j];
                dist2 += diff * diff;
            }
            phi[m] = expf(-dist2 / denom);
        }
        // linear output
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            const float *w = W_out + (long)c * M;
            for (int m = 0; m < M; m++) sum += w[m] * phi[m];
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```