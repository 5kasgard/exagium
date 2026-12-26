```hypothesis
Family: label-nystrom-rbf — kernel ridge classification with an RBF kernel evaluated at k-means landmark centers (Nyström-style). Optdigits lives on smooth 8x8 intensity manifolds; an RBF kernel ridge fit typically reaches ~0.99, above label-gbdt's 0.9791, and past answers show kernel/poly families near the top (poly 0.9895, krr 0.9916). Inference is only M distance evaluations (M ≈ 200–400 landmarks, 64 dims), so ~10–30k instructions/item — comparable to or cheaper than gbdt's 41.7k. Tuning (sigma, lambda, M) happens strictly on the last 20% of train.in by file order; k-means is seeded so two runs give byte-identical weights. Failure mode: if dev accuracy stays below ~0.979 or landmarks needed for accuracy push cost above gbdt's, the smooth-manifold hypothesis is wrong and the family should be dropped.
```

```python
"""label-nystrom-rbf: RBF kernel ridge classifier at k-means landmarks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Weights: int32 magic 0x52424631, d, M, C; float32 centers[M][d], coef (=1/(2*sigma^2*256), raw-distance scale),
W[(M+1)][C] (last row is the bias). Hyperparams tuned on the last 20% of train.in (file order), then refit on all."""
import json, math, struct, sys

import numpy as np

SEED = 1
M_GRID = (200, 400)
SIGMA_GRID = (1.0, 2.0, 4.0, 8.0)   # raw pixel units (pixels are 0..16)
LAM_GRID = (0.01, 0.1, 1.0)
KM_ITERS = 12
SCALE = 16.0
MAGIC = 0x52424631


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, M, rng):
    n = X.shape[0]
    centers = np.empty((M, X.shape[1]), np.float64)
    centers[0] = X[rng.integers(n)]
    d2 = ((X - centers[0]) ** 2).sum(1)
    for m in range(1, M):
        p = d2 / d2.sum()
        centers[m] = X[rng.choice(n, p=p)]
        d2 = np.minimum(d2, ((X - centers[m]) ** 2).sum(1))
    for _ in range(KM_ITERS):
        dist = ((X ** 2).sum(1)[:, None] + (centers ** 2).sum(1)[None, :]
                - 2.0 * (X @ centers.T))
        lab = dist.argmin(1)
        for m in range(M):
            sel = X[lab == m]
            if len(sel):
                centers[m] = sel.mean(0)
    return centers


def fit_predict(Xtr, ytr, Xev, centers, sigma, lam, C):
    def ker(X):
        d2 = ((X ** 2).sum(1)[:, None] + (centers ** 2).sum(1)[None, :]
              - 2.0 * (X @ centers.T))
        return np.exp(-np.maximum(d2, 0.0) / (2.0 * sigma * sigma))
    Ktr = np.hstack([ker(Xtr), np.ones((len(Xtr), 1))])
    Y = np.zeros((len(Xtr), C), np.float64)
    Y[np.arange(len(Xtr)), ytr] = 1.0
    A = Ktr.T @ Ktr + lam * np.eye(Ktr.shape[1])
    W = np.linalg.solve(A, Ktr.T @ Y)
    Kev = np.hstack([ker(Xev), np.ones((len(Xev), 1))])
    return (Kev @ W).argmax(1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    Xs = X.astype(np.float64) / SCALE
    cut = n - n // 5                      # tuning split: last 20%, file order
    Xa, ya, Xt, yt = Xs[:cut], y[:cut], Xs[cut:], y[cut:]
    best = (-1.0, None)
    for M in M_GRID:
        rng = np.random.default_rng(SEED + M)
        centers = kmeans(Xa, M, rng)
        for sigma in SIGMA_GRID:
            for lam in LAM_GRID:
                acc = float((fit_predict(Xa, ya, Xt, centers, sigma, lam, C) == yt).mean())
                if acc > best[0]:
                    best = (acc, (M, sigma, lam, centers))
    M, sigma, lam, centers = best[1]
    centers = kmeans(Xs, M, np.random.default_rng(SEED + M))  # refit landmarks on all data
    K = np.hstack([np.exp(-np.maximum(
        (Xs ** 2).sum(1)[:, None] + (centers ** 2).sum(1)[None, :] - 2.0 * (Xs @ centers.T), 0.0)
        / (2.0 * sigma * sigma)), np.ones((n, 1))])
    Y = np.zeros((n, C), np.float64)
    Y[np.arange(n), y] = 1.0
    W = np.linalg.solve(K.T @ K + lam * np.eye(M + 1), K.T @ Y)
    out = struct.pack("<4i", MAGIC, d, M, C)
    out += centers.astype("<f4").tobytes()
    out += struct.pack("<f", 1.0 / (2.0 * sigma * sigma * SCALE * SCALE))
    out += W.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-nystrom-rbf: RBF kernel ridge at k-means landmarks. ./infer weights.bin in.rec N
 * Weights: int32 magic 0x52424631, d, M, C; float32 centers[M][d], coef, W[(M+1)][C] (last row = bias).
 * Scores each record: k_m = exp(-coef * ||x - c_m||^2) (raw byte scale), score_c = sum k_m*W[m][c] + W[M][c];
 * argmax, first max wins. Output: one byte per record, the class index. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x52424631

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], M = hd[2], C = hd[3];
    if (d < 1 || M < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)M * d + 1 + (long)(M + 1) * C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *centers = (const float *)(hd + 4);
    float coef;
    memcpy(&coef, centers + (long)M * d, sizeof(float));
    const float *W = centers + (long)M * d + 1;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *k = malloc(sizeof(float) * M), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        for (int m = 0; m < M; m++) {
            const float *c = centers + (long)m * d;
            float dd = 0.0f;
            for (int j = 0; j < d; j++) { float e = (float)xi[j] - c[j]; dd += e * e; }
            k[m] = expf(-dd * coef);
        }
        for (int c = 0; c < C; c++) s[c] = W[(long)M * C + c];
        for (int m = 0; m < M; m++) {
            float km = k[m];
            const float *wm = W + (long)m * C;
            for (int c = 0; c < C; c++) s[c] += km * wm[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        fputc(best, stdout);
    }
    return 0;
}
```