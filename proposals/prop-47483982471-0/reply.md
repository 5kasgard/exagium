```hypothesis
Family: label-lda-centroid (LDA projection + nearest centroid).
Why: optdigits features are ordinal pixel counts; LDA finds a low-dimensional subspace (≤9 dims) that maximizes class separation under a shared-covariance Gaussian assumption, then classifies by Euclidean distance to class centroids. This is a strong parametric baseline for such data, often matching or beating logistic regression with fewer operations (64×9 + 10×9 ≈ 666 mul-adds vs 640 for linear). We tune the within-class scatter regularization ε on the last 20% of train.in.
Failure signal: If dev accuracy ≤ 0.9613 (label-linear), the Gaussian/shared-covariance assumption is too restrictive for this task.
```

```python
"""label-lda-centroid: LDA projection to (C-1) dims + nearest centroid.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
EPS_CANDIDATES = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]  # regularization for Sw


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def standardize(X, mean, std):
    return (X - mean) / std


def lda_fit(X, y, C, eps):
    """Return projection matrix W (d x (C-1)) and class centroids in projected space (C x (C-1))."""
    n, d = X.shape
    # overall mean
    mu = X.mean(axis=0)
    # within-class scatter
    Sw = np.zeros((d, d), dtype=np.float64)
    class_means = np.zeros((C, d), dtype=np.float64)
    for c in range(C):
        Xc = X[y == c]
        if len(Xc) == 0:
            continue
        mc = Xc.mean(axis=0)
        class_means[c] = mc
        Sw += (Xc - mc).T @ (Xc - mc)
    Sw += eps * np.eye(d)  # regularization
    # between-class scatter
    Sb = np.zeros((d, d), dtype=np.float64)
    for c in range(C):
        nc = (y == c).sum()
        if nc == 0:
            continue
        diff = (class_means[c] - mu).reshape(-1, 1)
        Sb += nc * (diff @ diff.T)
    # solve generalized eigenvalue problem Sw^-1 Sb
    # use eigh on Sw^-1 Sb via Cholesky for stability
    L = np.linalg.cholesky(Sw)
    Linv = np.linalg.inv(L)
    M = Linv @ Sb @ Linv.T
    evals, evecs = np.linalg.eigh(M)
    # sort descending
    idx = np.argsort(evals)[::-1]
    evecs = evecs[:, idx]
    # top C-1 eigenvectors
    W = Linv.T @ evecs[:, :C-1]  # d x (C-1)
    # project class means
    centroids = class_means @ W  # C x (C-1)
    return W, centroids


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]

    # standardize per feature (ordinal)
    mean = X.mean(axis=0).astype(np.float64)
    std = X.std(axis=0).astype(np.float64)
    std[std == 0] = 1.0
    Z = standardize(X.astype(np.float64), mean, std)

    # split: last 20% for tuning
    tune_start = int(0.8 * n)
    Z_train, Z_tune = Z[:tune_start], Z[tune_start:]
    y_train, y_tune = y[:tune_start], y[tune_start:]

    best_eps, best_acc = EPS_CANDIDATES[0], -1.0
    for eps in EPS_CANDIDATES:
        W, centroids = lda_fit(Z_train, y_train, C, eps)
        # project tuning set
        Zt_proj = Z_tune @ W
        # nearest centroid
        dists = ((Zt_proj[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        pred = dists.argmin(axis=1)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc, best_eps = acc, eps

    # retrain on all data with best_eps
    W, centroids = lda_fit(Z, y, C, best_eps)

    # pack weights: magic, d, k, C; float32 mean[d], std[d], W[d][k], centroids[C][k]
    k = C - 1
    magic = 0x4C444131  # 'LDA1'
    header = struct.pack("<4i", magic, d, k, C)
    mean32 = mean.astype(np.float32)
    std32 = std.astype(np.float32)
    W32 = W.astype(np.float32)
    cent32 = centroids.astype(np.float32)
    out = header + mean32.tobytes() + std32.tobytes() + W32.tobytes() + cent32.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-lda-centroid inference: ./infer weights.bin in.rec N
 * Input record: d bytes (uint8). Output record: 1 byte class index. */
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
    if (C < 1 || C > 256 || k != C - 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (2L * d + (long)k * (d + C));
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *W = std + d;           // d x k, row-major
    const float *centroids = W + (long)d * k; // C x k, row-major

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *proj = malloc(sizeof(float) * k);
    float *dists = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t reclen; const unsigned char *xi = next_rec(x, nx, &pos, &reclen);
        if ((int)reclen != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, reclen, d); return 3; }
        // standardize
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / std[j];
        // project: proj = z^T W
        for (int c = 0; c < k; c++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += z[j] * W[(long)j * k + c];
            proj[c] = sum;
        }
        // distances to centroids
        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            for (int u = 0; u < k; u++) {
                float diff = proj[u] - centroids[(long)c * k + u];
                sum += diff * diff;
            }
            dists[c] = sum;
        }
        // argmin
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (dists[c] < dists[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```