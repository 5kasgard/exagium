```hypothesis
Family: label-rbf (RBF network with class-conditional centers). Optdigits' 64 ordinal pixels suit local
representations; RBF centers per class capture within-class variance (e.g., stroke variations) that a global
linear model misses. Training: z-score features, k-means (k=3/class, fixed seed) for 30 centers, median
pairwise distance for sigma, ridge regression for output weights. Inference: 30*64 distance ops + 30*10
multiply-adds. Fails if centers collapse or sigma is ill-conditioned (accuracy <= label-linear).
```
```python
"""label-rbf: RBF network with class-conditional centers for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: ordinal z-scored per feature (like label-linear). 3 centers per class via k-means (seed 1).
RBF width sigma = median pairwise distance between centers. Output weights via ridge regression (lambda=1e-3).
Exports: magic 0x52424631, d, K, C; float32 mean[d], std[d], centers[K][d], sigma, W[K][C], b[C]."""
import json, math, struct, sys

import numpy as np

K_PER_CLASS = 3
SEED = 1
LAMBDA = 1e-3
KMEANS_ITERS = 20


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, K, rng, iters=20):
    n, d = X.shape
    idx = rng.choice(n, K, replace=False)
    centers = X[idx].copy()
    for _ in range(iters):
        diff = X[:, None, :] - centers[None, :, :]
        dist2 = (diff * diff).sum(axis=2)
        assign = dist2.argmin(axis=1)
        new_centers = np.zeros_like(centers)
        counts = np.zeros(K, dtype=np.int32)
        for i in range(n):
            c = assign[i]
            new_centers[c] += X[i]
            counts[c] += 1
        for k in range(K):
            if counts[k] > 0:
                new_centers[k] /= counts[k]
            else:
                new_centers[k] = X[rng.integers(n)]
        if np.allclose(centers, new_centers):
            break
        centers = new_centers
    return centers


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    rng = np.random.default_rng(SEED)

    # Ordinal z-score encoding per feature
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = ((X_bytes.astype(np.float32) - mean) / std).astype(np.float32)

    # K centers per class via k-means
    centers_list = []
    for c in range(C):
        Xc = X[y == c]
        if len(Xc) == 0:
            centers_list.append(rng.uniform(-1, 1, (K_PER_CLASS, d)).astype(np.float32))
        else:
            centers_list.append(kmeans(Xc, K_PER_CLASS, rng, KMEANS_ITERS))
    centers = np.vstack(centers_list).astype(np.float32)  # (K, d) where K = C * K_PER_CLASS
    K = centers.shape[0]

    # Sigma = median pairwise distance between centers
    pdist = []
    for i in range(K):
        for j in range(i + 1, K):
            pdist.append(math.sqrt(((centers[i] - centers[j]) ** 2).sum()))
    sigma = float(np.median(pdist)) if pdist else 1.0
    if sigma == 0:
        sigma = 1.0
    gamma = 1.0 / (2.0 * sigma * sigma)

    # Design matrix Phi: exp(-gamma * ||x - c||^2)
    n = X.shape[0]
    Phi = np.empty((n, K), dtype=np.float32)
    for i in range(n):
        diff = X[i] - centers
        dist2 = (diff * diff).sum(axis=1)
        Phi[i] = np.exp(-gamma * dist2)

    # Ridge regression: (Phi^T Phi + lambda I) W = Phi^T Y
    Y = np.zeros((n, C), dtype=np.float32)
    Y[np.arange(n), y] = 1.0
    A = Phi.T @ Phi + LAMBDA * np.eye(K, dtype=np.float32)
    B = Phi.T @ Y
    W = np.linalg.solve(A, B).astype(np.float32)  # (K, C)
    b = np.zeros(C, dtype=np.float32)  # bias (Phi already has effective bias via centers)

    # Pack weights
    magic = 0x52424631  # 'RBF1'
    out = struct.pack("<4i", magic, d, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += centers.astype("<f4").tobytes()
    out += struct.pack("<f", sigma)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rbf inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: 1 byte class index.
 * Weights format: magic(0x52424631), d, K, C; mean[d], std[d], centers[K][d], sigma, W[K][C], b[C] (all float32 LE). */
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
    if (hd[0] != 0x52424631) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 16 + (size_t)d * 4 * 2 + (size_t)K * d * 4 + 4 + (size_t)K * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 16);
    const float *std = mean + d;
    const float *centers = std + d;
    const float *sigma_ptr = (const float *)(centers + (size_t)K * d);
    float sigma = *sigma_ptr;
    const float *W = (const float *)(sigma_ptr + 1);
    const float *b = W + (size_t)K * C;
    float gamma = 1.0f / (2.0f * sigma * sigma);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = (float *)malloc(d * sizeof(float));
    float *phi = (float *)malloc(K * sizeof(float));
    float *scores = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mean[j]) / std[j];
        }
        for (int cidx = 0; cidx < K; cidx++) {
            float dist2 = 0.0f;
            const float *c = centers + (size_t)cidx * d;
            for (int j = 0; j < d; j++) {
                float diff = z[j] - c[j];
                dist2 += diff * diff;
            }
            phi[cidx] = expf(-gamma * dist2);
        }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int cidx = 0; cidx < K; cidx++) {
            float ph = phi[cidx];
            const float *w = W + (size_t)cidx * C;
            for (int c = 0; c < C; c++) scores[c] += ph * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```