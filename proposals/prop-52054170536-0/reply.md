```hypothesis
Family: label-rbfbridge — a fixed-size RBF network trained in closed form. k-means (seeded, deterministic) places M=150..300 centroids on the 64-D pixels; features are exp(-||x-c||²/2σ²); class weights come from ridge regression (one linear solve, no SGD, so training is fast and exactly reproducible).
Why it should do well: optdigits classes are compact blobs in pixel space, so a few hundred local kernels span them well; the closed-form fit on ~200 features should land between label-linear (0.9613) and krr (0.9916) but with inference ~M·(64 mults + 1 exp) + M·10 ≈ 15–25k Irs/item — cheaper than label-gbdt's 41743 at similar or better accuracy than 0.9791. Settings (M, σ, λ) are chosen only on the tuning split (last 20% of train.in), then retrained on all of train.
Falsification: if tuning-split-selected RBF nets cannot exceed ~0.979 on dev, or their kernel+exp cost exceeds gbdt's ns/item at matched accuracy, the family does not earn its place.
```
```python
"""label-rbfbridge: closed-form RBF network for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single process)
Seeded k-means places M centroids on the raw d-byte vectors; features z_m = exp(-||x-c_m||^2 / (2 sigma^2));
ridge regression to one-hot targets gives W (M x C) and bias b. Hyperparameters (M, sigma, lam) are selected
by accuracy on the tuning split (last 20% of train.in, file order), then refit on all of train.
weights.bin: int32 magic 0x52424631, M, d, C; float32 scale (1/(2 sigma^2)); float32 centers[M][d];
float32 W[M][C]; float32 b[C]."""
import json, struct, sys

import numpy as np

SEED = 1
GRID_M = [150, 300]
GRID_SIGMA = [3.0, 5.0, 8.0, 12.0]
GRID_LAM = [0.01, 0.1, 1.0]
KM_ITERS = 15
MAGIC = 0x52424631


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, M, rng):
    """k-means++ seeding + Lloyd iterations; fully deterministic given rng."""
    n = X.shape[0]
    centers = np.empty((M, X.shape[1]), np.float64)
    centers[0] = X[rng.integers(n)]
    d2 = ((X - centers[0]) ** 2).sum(1)
    for m in range(1, M):
        tot = d2.sum()
        if tot <= 0:
            centers[m:] = X[rng.integers(n, size=M - m)]
            break
        centers[m] = X[rng.choice(n, p=d2 / tot)]
        d2 = np.minimum(d2, ((X - centers[m]) ** 2).sum(1))
    for _ in range(KM_ITERS):
        dist = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(2)
        lab = dist.argmin(1)
        new = centers.copy()
        for m in range(M):
            sel = X[lab == m]
            if len(sel):
                new[m] = sel.mean(0)
        if np.allclose(new, centers):
            centers = new
            break
        centers = new
    return centers


def feats(X, centers, sigma2):
    d2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(2)
    return np.exp(-d2 / sigma2)


def fit(X, y, C, M, sigma, lam, rng):
    centers = kmeans(X, M, rng)
    Z = feats(X, centers, 2.0 * sigma * sigma)
    Y = np.eye(C)[y]
    A = Z.T @ Z + lam * np.eye(M)
    W = np.linalg.solve(A, Z.T @ Y)
    b = Y.mean(0) - Z.mean(0) @ W
    return centers, W, b


def predict(X, centers, W, b, sigma2):
    return feats(X, centers, sigma2) @ W + b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    nt = n - n // 5  # tuning split: last 20% in file order
    Xa, ya, Xt, yt = X[:nt], y[:nt], X[nt:], y[nt:]

    best = None  # (acc, -M is not used; strict > keeps earliest grid point on ties)
    for M in GRID_M:
        for sigma in GRID_SIGMA:
            for lam in GRID_LAM:
                centers, W, b = fit(Xa, ya, C, M, sigma, np.random.default_rng(SEED))
                acc = float((predict(Xt, centers, W, b, 2 * sigma * sigma).argmax(1) == yt).mean())
                if best is None or acc > best[0]:
                    best = (acc, M, sigma, lam)
    _, M, sigma, lam = best

    centers, W, b = fit(X, y, C, M, sigma, np.random.default_rng(SEED))
    out = struct.pack("<5i", MAGIC, M, d, C, 0)
    out += struct.pack("<f", np.float32(1.0 / (2.0 * sigma * sigma)))
    out += centers.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rbfbridge inference: ./infer weights.bin in.rec N
 * weights.bin: int32 magic 0x52424631, M, d, C, pad; float32 scale; float32 centers[M][d];
 * float32 W[M][C]; float32 b[C]. Each input record is d bytes; output is one byte, the argmax
 * class (first max wins). Validates the weights size; never reads past buffers. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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
    if (nw < 24 || memcmp(wb, "RBF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t M, d, C, pad;
    memcpy(&M, wb + 4, 4); memcpy(&d, wb + 8, 4); memcpy(&C, wb + 12, 4); memcpy(&pad, wb + 16, 4);
    float scale;
    memcpy(&scale, wb + 24, 4);
    if (M < 1 || M > 65536 || d < 1 || d > 65536 || C < 1 || C > 256 || pad != 0 ||
        !(scale > 0.0f && scale < INFINITY) ||
        nw != 28L + 4L * ((long)M * d + (long)M * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *centers = (const float *)(wb + 28);
    const float *W = centers + (long)M * d;
    const float *b = W + (long)M * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    if (!acc) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = b[c];
        for (int m = 0; m < M; m++) {
            const float *c0 = centers + (long)m * d;
            float d2 = 0.0f;
            for (int j = 0; j < d; j++) {
                float t = (float)xi[j] - c0[j];
                d2 += t * t;
            }
            float z = expf(-d2 * scale);
            const float *wm = W + (long)m * C;
            for (int c = 0; c < C; c++) acc[c] += z * wm[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```