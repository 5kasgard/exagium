```hypothesis
Family: label-rbfnet — an RBF network: k-means++ centers on the raw 64-byte pixel vectors (fixed seed, deterministic), Gaussian hidden units, and a closed-form ridge solve to one-hot targets, with K and lambda tuned only on the card's last-20% tuning split, then refit on all of train.
Why it should do well: optdigits is nearly cluster-separable, and prior prototype families (proto 0.976, lvq 0.978) already approach GBDT without any trained output layer; a trained ridge head on top of Gaussian kernels on tuned centers should add several points, plausibly ≥0.98, i.e. beat label-gbdt's 0.9791. Cost is low because pixels take only 17 values: inference precomputes per-byte (v-c)² tables, so an item costs ~d*K table adds, K expf, and K*C multiply-adds (~10-20k instructions, cheaper than GBDT's 41743).
What would show it does not: if tuned RBF nets plateau near the prototype families' ~0.976-0.978 on dev while costing more than label-linear, the Gaussian-kernel head adds nothing over plain prototypes and the family is not worth keeping.
```
```python
"""label-rbfnet: k-means++ Gaussian RBF network for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
K-means++ centers (fixed seed), Gaussian hidden units, ridge-solved linear head. K and lambda are chosen on the
last 20% of train.in (file order), then the model is refit on all of train with the same seed.
Weights: int32 magic 0x52424631, d, K, C; float32 t2 (=1/(2 sigma^2)); float32 T[d][256][K] with (v-c_jk)^2*t2;
float32 W[K][C]; float32 b[C]. Output score = b[c] + sum_k exp(-T[j][x[j]][k] summed over j) * W[k][c]."""
import json, math, os, struct, sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np

SEED, ITERS = 1, 25


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, K, rng):
    n = len(X)
    d2 = ((X - X[rng.integers(n)]) ** 2).sum(1)
    C = np.empty((K, X.shape[1]))
    C[0] = X[np.argmax(d2)] if d2.sum() == 0 else X[rng.choice(n, p=d2 / d2.sum())]
    d2 = np.minimum(d2, ((X - C[0]) ** 2).sum(1))
    for k in range(1, K):
        s = d2.sum()
        C[k] = X[rng.integers(n)] if s <= 0 else X[rng.choice(n, p=d2 / s)]
        d2 = np.minimum(d2, ((X - C[k]) ** 2).sum(1))
    for _ in range(ITERS):
        D = (X * X).sum(1)[:, None] - 2.0 * X @ C.T + (C * C).sum(1)[None, :]
        lab = D.argmin(1)
        for k in range(K):
            m = lab == k
            if m.any():
                C[k] = X[m].mean(0)
    return C


def fit(X, y, K, lam, C_classes):
    rng = np.random.default_rng(SEED)
    Xf = X.astype(np.float64)
    Cn = kmeans(Xf, K, rng)
    D = (Xf * Xf).sum(1)[:, None] - 2.0 * Xf @ Cn.T + (Cn * Cn).sum(1)[None, :]
    np.maximum(D, 0.0, out=D)
    lab = D.argmin(1)
    dmin = D[np.arange(len(Xf)), lab]
    sig = dmin.mean()
    if sig <= 0:
        sig = 1.0
    t2 = 1.0 / (2.0 * sig * sig)
    Phi = np.exp(-D * t2)
    Phi = np.concatenate([Phi, np.ones((len(Xf), 1))], axis=1)
    Y = np.zeros((len(y), C_classes))
    Y[np.arange(len(y)), y] = 1.0
    R = lam * np.eye(K + 1)
    R[K, K] = 0.0
    W = np.linalg.solve(Phi.T @ Phi + R, Phi.T @ Y)
    return Cn, t2, W[:K], W[K]


def score(X, Cn, t2, W, b):
    Xf = X.astype(np.float64)
    D = (Xf * Xf).sum(1)[:, None] - 2.0 * Xf @ Cn.T + (Cn * Cn).sum(1)[None, :]
    H = np.exp(-np.maximum(D, 0.0) * t2)
    return (H @ W + b).argmax(1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    nt = (len(X) * 4) // 5
    Xt, yt, Xv, yv = X[:nt], y[:nt], X[nt:], y[nt:]
    best = (-1.0, None)
    for K in (48, 64, 96):
        for lam in (0.1, 1.0, 10.0):
            Cn, t2, W, b = fit(Xt, yt, K, lam, C)
            acc = float((score(Xv, Cn, t2, W, b) == yv).mean())
            if acc > best[0]:
                best = (acc, (K, lam))
    K, lam = best[1]
    Cn, t2, W, b = fit(X, y, K, lam, C)
    T = np.empty((d, 256, K), dtype=np.float64)
    v = np.arange(256, dtype=np.float64)[:, None]
    for j in range(d):
        T[j] = (v - Cn[None, :, j]) ** 2 * t2
    out = struct.pack("<4i", 0x52424631, d, K, C)
    out += np.array([t2], dtype="<f4").tobytes()
    out += T.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rbfnet inference: ./infer weights.bin in.rec N
 * Weights (see train.py): int32 magic 0x52424631, d, K, C; float32 t2; float32 T[d][256][K] (already
 * (v-c)^2*t2); float32 W[K][C]; float32 b[C]. Per item: acc[k] = sum_j T[j][x[j]][k], h = expf(-acc),
 * score[c] = b[c] + sum_k h[k]*W[k][c]; argmax, first max wins. One byte out per record. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x52424631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d < 1 || K < 1 || C < 1 || C > 256 ||
        nw != 20L + 4L * ((long)d * 256 * K + (long)K * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *t2p = (const float *)(hd + 4);
    const float *T = t2p + 1, *W = T + (long)d * 256 * K, *b = W + (long)K * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * (size_t)K);
    float *s = malloc(sizeof(float) * (size_t)C);
    if (!acc || !s) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int u = 0; u < K; u++) acc[u] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * K;
            for (int u = 0; u < K; u++) acc[u] += t[u];
        }
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int u = 0; u < K; u++) {
            float h = expf(-acc[u]);
            const float *wu = W + (long)u * C;
            for (int c = 0; c < C; c++) s[c] += h * wu[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```