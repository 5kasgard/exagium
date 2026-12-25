```hypothesis
Family: label-pcann — PCA-reduced k-nearest-neighbour classifier. PCA is fit on the training pixels (deterministic eigh of the covariance), all training points are projected to D dims, and inference is exact kNN in that subspace with per-item cost O(n*D + d*D) instead of O(n*d).

Why it should do well here: optdigits is highly redundant (64 ordinal pixels, low intrinsic dimension), so 20-30 PCs keep nearly all discriminative variance. Full-dimensional kNN already gets 0.9718; PCA denoising plus k/dim tuning on the card's tuning split typically matches or beats that, while cutting distance cost ~3x versus label-knn. Even if it does not beat label-gbdt (0.9791), matching label-knn (0.9718) at roughly 1/20 of its 2.24M Ir/item would satisfy the goal.

Falsification: if tuning-split accuracy of the best (D, k) config is below label-knn's dev accuracy minus noise, or measured Ir/item is not substantially below label-knn's, the family does not pay for its projection overhead and should be rejected.

Risk noted: PCA projection in float32 (C) vs float64 (tuning) can flip a few near-tie neighbours; ties in the vote break to the smallest class in both implementations.
```

```python
"""label-pcann: PCA-reduced kNN for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Hyper-parameters (D = PCA dims, k = neighbours) chosen on the card's tuning split (last 20% of train.in,
file order), then PCA and the prototype set are refit on all of train.
Weights: int32 magic 0x4B4E314E, d, D, n, k; float32 mean[d]; float32 comp[D*d] (row-major, D rows);
float32 proj[n*D]; uint8 labels[n]."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json
import struct
import sys

import numpy as np

SEED = 1
DIMS = (16, 20, 24, 32)
KS = (1, 3, 5, 7, 9)
MAGIC = 0x4B4E314E


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fit_pca(X, D):
    mean = X.mean(axis=0)
    Xc = X - mean
    cov = (Xc.T @ Xc) / len(X)
    w, V = np.linalg.eigh(cov)  # ascending
    order = np.argsort(-w, kind="stable")[:D]
    return mean, V[:, order].T  # comp[D, d]


def knn_eval(Ptr, ytr, Pte, yte, k):
    d2 = ((Pte[:, None, :] - Ptr[None, :, :]) ** 2).sum(axis=2)
    pred = np.empty(len(Pte), dtype=np.int64)
    for i in range(len(Pte)):
        nn = np.argpartition(d2[i], k - 1)[:k]
        votes = np.bincount(ytr[nn], minlength=10)
        pred[i] = int(np.argmax(votes))
    return (pred == yte).mean()


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    T = int(n * 0.8)  # tuning split: last 20% is the holdout
    rng = np.random.default_rng(SEED)  # fixed seed; nothing random is actually used
    del rng

    Xa, ya, Xb, yb = X[:T], y[:T], X[T:], y[T:]
    best = None
    for D in DIMS:
        mean, comp = fit_pca(Xa, D)
        Pa, Pb = (Xa - mean) @ comp.T, (Xb - mean) @ comp.T
        for k in KS:
            kk = min(k, T)
            acc = knn_eval(Pa, ya, Pb, yb, kk)
            key = (-acc, D, k)
            if best is None or key < best[0]:
                best = (key, D, kk)
    D, k = best[1], best[2]

    mean, comp = fit_pca(X, D)
    P = ((X - mean) @ comp.T).astype(np.float32)
    out = struct.pack("<5i", MAGIC, d, D, n, k)
    out += mean.astype("<f4").tobytes()
    out += comp.astype("<f4").tobytes()
    out += P.astype("<f4").tobytes()
    out += y.astype(np.uint8).tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-pcann inference: ./infer weights.bin in.rec N
 * Projects each d-byte record onto D PCA components, exact kNN over n prototypes, majority vote
 * (ties: smallest class). Weights format: see train.py. Validates the weights file size. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXK 16
#define INF 1e30f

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
    if (nw < 20 || wb[0] || wb[1] || wb[2] || wb[3] != 0x4B) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, D, n, k;
    memcpy(&d, wb + 4, 4); memcpy(&D, wb + 8, 4); memcpy(&n, wb + 12, 4); memcpy(&k, wb + 16, 4);
    if (d < 1 || D < 1 || D > d || n < 1 || k < 1 || k > MAXK) { fprintf(stderr, "bad header\n"); return 3; }
    long expect = 20 + 4L * d + 4L * D * d + 4L * n * D + n;
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = (const float *)(wb + 20);
    const float *comp = mean + d;
    const float *protos = comp + (long)D * d;
    const unsigned char *lab = (const unsigned char *)(protos + (long)n * D);
    kk_ = k;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *p = malloc(sizeof(float) * D);
    float bd[MAXK]; int bi[MAXK];
    int votes[256];
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        for (int j = 0; j < D; j++) {
            float s = 0.0f;
            const float *c = comp + (long)j * d;
            for (int t = 0; t < d; t++) s += ((float)xi[t] - mean[t]) * c[t];
            p[j] = s;
        }
        for (int q = 0; q < k; q++) { bd[q] = INF; bi[q] = -1; }
        for (int m = 0; m < n; m++) {
            const float *pr = protos + (long)m * D;
            float s = 0.0f;
            for (int j = 0; j < D; j++) { float e = p[j] - pr[j]; s += e * e; }
            if (s < bd[k - 1]) {
                int q = k - 1;
                while (q > 0 && bd[q - 1] > s) { bd[q] = bd[q - 1]; bi[q] = bi[q - 1]; q--; }
                bd[q] = s; bi[q] = m;
            }
        }
        memset(votes, 0, sizeof votes);
        for (int q = 0; q < k; q++) votes[lab[bi[q]]]++;
        int best = 0;
        for (int c = 1; c < 256; c++) if (votes[c] > votes[best]) best = c;
        unsigned char outb = (unsigned char)best;
        putchar(outb);
    }
    return 0;
}
```