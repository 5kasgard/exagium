```hypothesis
Family: label-nystrom-rbf — a Nyström-approximated RBF-kernel one-vs-all ridge classifier, exported as per-byte tables.
Why: the RBF kernel is a strong fit for optdigits (small pixel-count vectors, classes are tight manifolds); the earlier
"poly" family already reached 0.9895, and a kernel view typically beats both the linear table (0.9613) and gbdt
(0.9791) here. Inference is table-friendly: the squared distance to each landmark decomposes as a sum over pixels of
(value - landmark_pixel)^2, so each byte lookup adds m numbers; then m expf's and an m×C dot. With m=256 landmarks
this should cost ~25-35k instructions/item, at or below label-gbdt's 41743, with accuracy near the RBF-SVM regime
(~0.98-0.99 on optdigits). Sigma and lambda are chosen on the card's tuning split (last 20% of train.in, file order),
then refit on all of train. Failure signature: if tuning accuracy of the best (sigma, lambda) stays at or below the
linear table's ~0.96, the kernel approximation (few landmarks, no feature centering) is too weak and the family fails.
Determinism: closed-form ridge, fixed landmark stride, no RNG at all.
```

```python
"""Nyström RBF-kernel ridge classifier for label tasks with fixed-size byte items (label-nystrom-rbf).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, single thread)
Landmarks: m evenly spaced training rows (stride, unique). Features: z_l = exp(-||x - L_l||^2 / (2 sigma^2)),
augmented with a constant 1. One-vs-all ridge in closed form. sigma and lambda chosen on the tuning split
(last 20% of train.in, file order), then refit on all of train.
Weights: int32 magic 0x4E595331, d, m, C; float32 sigma2 (=2*sigma^2); float32 T[d][256][m] with
T[j][v][l] = (v - L[j][l])^2; float32 B[m+1][C] (last row = intercept)."""
import json
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import struct
import sys

import numpy as np

M = 256
MAGIC = 0x4E595331
SIGMAS = (8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0)
LAMBDAS = (1e-4, 1e-3, 1e-2)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def landmarks(Xf):
    idx = np.unique(np.linspace(0, len(Xf) - 1, min(M, len(Xf))).astype(int))
    return Xf[idx].astype(np.float64)


def feats(X, L, sigma):
    d2 = (X * X).sum(1)[:, None] + (L * L).sum(1)[None, :] - 2.0 * (X @ L.T)
    np.maximum(d2, 0.0, out=d2)
    Z = np.exp(-d2 / (2.0 * sigma * sigma))
    return np.concatenate([Z, np.ones((len(Z), 1))], axis=1)


def solve_ridge(Z, Y, lam):
    k = Z.shape[1]
    return np.linalg.solve(Z.T @ Z + lam * np.eye(k), Z.T @ Y)


def evaluate(Xtr, ytr, Xev, yev, sigma, lam):
    L = landmarks(Xtr)
    Ztr, Zev = feats(Xtr, L, sigma), feats(Xev, L, sigma)
    Y = np.eye(10, len(np.unique(ytr)))[:, np.unique(ytr)][:, :][:, ]  # placeholder, replaced below
    C = int(max(ytr.max(), yev.max())) + 1
    Y = np.zeros((len(ytr), C)); Y[np.arange(len(ytr)), ytr] = 1.0
    B = solve_ridge(Ztr, Y, lam)
    pred = (Zev @ B).argmax(1)
    return (pred == yev).mean(), B, L


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    split = n - n // 5  # tuning split: last 20% in file order
    Xtr, ytr, Xtu, ytu = X[:split], y[:split], X[split:], y[split:]

    best = (-1.0, SIGMAS[0], LAMBDAS[0])
    for sigma in SIGMAS:
        L = landmarks(Xtr)
        Ztr, Ztu = feats(Xtr, L, sigma), feats(Xtu, L, sigma)
        Y = np.zeros((len(ytr), C)); Y[np.arange(len(ytr)), ytr] = 1.0
        for lam in LAMBDAS:
            B = solve_ridge(Ztr, Y, lam)
            acc = ((Ztu @ B).argmax(1) == ytu).mean()
            if acc > best[0] + 1e-12:
                best = (acc, sigma, lam)
    _, sigma, lam = best

    L = landmarks(X)
    Z = feats(X, L, sigma)
    Y = np.zeros((n, C)); Y[np.arange(n), y] = 1.0
    B = solve_ridge(Z, Y, lam)

    m = L.shape[0]
    vals = np.arange(256, dtype=np.float64)[:, None]
    T = np.empty((d, 256, m), dtype=np.float64)
    for j in range(d):
        T[j] = (vals - L[j][None, :]) ** 2
    out = struct.pack("<4if", MAGIC, d, m, C, 2.0 * sigma * sigma)
    out += T.astype("<f4").tobytes()
    out += B.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Nystrom RBF-kernel ridge classifier: ./infer weights.bin in.rec N
 * dist_l = sum_j (x_j - L[j][l])^2 via per-byte tables; z_l = expf(-dist_l / sigma2);
 * score_c = B[m][c] + sum_l z_l * B[l][c]; output argmax class (first max wins). Format: see train.py. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || memcmp(wb, "NYS1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, m, C; float sigma2;
    memcpy(&d, wb + 4, 4); memcpy(&m, wb + 8, 4); memcpy(&C, wb + 12, 4); memcpy(&sigma2, wb + 16, 4);
    if (d < 1 || d > 65536 || m < 1 || m > 1024 || C < 1 || C > 256 || !(sigma2 > 0.0f) ||
        nw != 20 + 4L * ((long)d * 256 * m + (long)(m + 1) * C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(wb + 20);
    const float *B = T + (long)d * 256 * m;
    const float *Bint = B + (long)m * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *dist = malloc(sizeof(float) * m);
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(dist, 0, sizeof(float) * m);
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * m;
            for (int l = 0; l < m; l++) dist[l] += t[l];
        }
        for (int l = 0; l < m; l++) dist[l] = expf(-dist[l] / sigma2);
        for (int c = 0; c < C; c++) s[c] = Bint[c];
        for (int l = 0; l < m; l++) {
            float z = dist[l];
            const float *bl = B + (long)l * C;
            for (int c = 0; c < C; c++) s[c] += z * bl[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        fputc(best, stdout);
    }
    return 0;
}
```