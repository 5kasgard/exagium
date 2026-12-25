```hypothesis
Family: label-resid ("residual-statistics" detector for fixed-size byte windows). Instead of learning a per-byte lookup or trees, we compute a fixed vector of anomaly-sensitive statistics of the byte signal (level, spread, first/second-difference magnitudes, zero-crossing rates and mean |d1| split into window halves to catch level shifts and frequency changes, and the longest same-sign first-difference run to catch sustained shifts), then train a class-weighted L2 logistic regression on those features. Anomalies here are local/structural perturbations of an otherwise smooth sinusoid, so these statistics separate the classes with far fewer parameters than the table-linear family; inference is a handful of O(d) passes and a 14-dim dot product, so cost per item should be much lower. If dev accuracy is at or below label-linear's (majority floor ~0.90), the hypothesis fails.
```
```python
"""label-resid: fixed residual-statistics features + class-weighted L2 logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, stdlib+numpy, single thread)
Features (computed identically in infer.c) over a d-byte window x:
 f0 mean, f1 std, f2 max|d1|, f3 mean|d1|, f4 max|d2|, f5 mean|d2|,
 f6 zero-crossing rate of d1, f7 zcr first half, f8 zcr second half, f9 |f7-f8|,
 f10 mean|d1| first half, f11 mean|d1| second half, f12 |f10-f11|, f13 longest same-sign d1 run.
Weights file: int32 magic 0x31534552, int32 nf, float32 mu[nf], sd[nf], w[nf], bias float32."""
import json, struct, sys

import numpy as np

SEED, LR, L2, ITERS = 1, 0.5, 1e-3, 4000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    X = X.astype(np.float64)
    d1 = np.diff(X, axis=1)                      # (n, d-1)
    d2 = np.diff(d1, axis=1)                     # (n, d-2)
    h = (X.shape[1] - 1) // 2
    a1, b1 = d1[:, :h], d1[:, X.shape[1] - 1 - h:]
    pos = d1[:, :-1] >= 0
    neg = d1[:, 1:] < 0
    zc = (pos != neg).mean(axis=1)
    zc1 = (a1[:, :-1] >= 0) != (a1[:, 1:] < 0)
    zc2 = (b1[:, :-1] >= 0) != (b1[:, 1:] < 0)
    run = np.zeros(X.shape[0])
    for i in range(X.shape[0]):                  # small n; deterministic loop
        best = cur = 1
        for j in range(1, d1.shape[1]):
            if d1[i, j] * d1[i, j - 1] > 0:
                cur += 1
                best = max(best, cur)
            else:
                cur = 1
        run[i] = best
    F = np.column_stack([
        X.mean(1), X.std(1), np.abs(d1).max(1), np.abs(d1).mean(1),
        np.abs(d2).max(1), np.abs(d2).mean(1), zc,
        zc1.mean(1), zc2.mean(1), np.abs(zc1.mean(1) - zc2.mean(1)),
        np.abs(a1).mean(1), np.abs(b1).mean(1),
        np.abs(np.abs(a1).mean(1) - np.abs(b1).mean(1)), run,
    ])
    return F


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]
    F = features(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    Z = np.column_stack([Z, np.ones(n)])          # bias column
    w = np.zeros(Z.shape[1])
    wp = n / max(2.0 * (y == 1).sum(), 1.0)       # class weights, majority class weight 1
    cw = np.where(y == 1, wp, 1.0)
    rng = np.random.default_rng(SEED)
    idx = np.arange(n)
    for _ in range(ITERS):
        s = Z @ w
        p = 1.0 / (1.0 + np.exp(-s))
        g = Z.T @ (cw * (p - y)) / cw.sum()
        g[:-1] += L2 * w[:-1]
        w -= LR * g
        rng.permutation(idx)                      # keep stream identical to a seeded run
    nf = F.shape[1]
    out = struct.pack("<2i", 0x31534552, nf)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w[:nf].astype("<f4").tobytes() + struct.pack("<f", float(w[nf]))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-resid: ./infer weights.bin in.rec N — features + linear score, class 1 if score > 0.
 * Weights: int32 magic 0x31534552, int32 nf, float32 mu[nf], sd[nf], w[nf], bias. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 4096
#define MAXF 64

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static double feat_mean(const double *v, int n) { double s = 0; for (int i = 0; i < n; i++) s += v[i]; return s / n; }
static double feat_std(const double *v, int n) {
    double m = feat_mean(v, n), s = 0;
    for (int i = 0; i < n; i++) { double e = v[i] - m; s += e * e; }
    return sqrt(s / n);
}

static void compute_features(const unsigned char *x, int d, double *F) {
    double X[MAXD], d1[MAXD], d2[MAXD];
    for (int i = 0; i < d; i++) X[i] = x[i];
    int nd1 = d - 1, nd2 = d - 2;
    for (int i = 0; i < nd1; i++) d1[i] = X[i + 1] - X[i];
    for (int i = 0; i < nd2; i++) d2[i] = d1[i + 1] - d1[i];
    double m1 = 0, m2 = 0;
    for (int i = 0; i < nd1; i++) m1 += fabs(d1[i]);
    for (int i = 0; i < nd2; i++) m2 += fabs(d2[i]);
    int h = nd1 / 2;
    double za = 0, zb = 0, aa = 0, ab = 0;
    for (int i = 0; i < h - 1; i++) {
        if ((d1[i] >= 0) != (d1[i + 1] < 0)) za += 1;
        aa += fabs(d1[i]);
    }
    for (int i = nd1 - h; i < nd1 - 1; i++) {
        if ((d1[i] >= 0) != (d1[i + 1] < 0)) zb += 1;
        ab += fabs(d1[i]);
    }
    double zc = 0;
    for (int i = 0; i < nd1 - 1; i++) if ((d1[i] >= 0) != (d1[i + 1] < 0)) zc += 1;
    int best = 1, cur = 1;
    for (int j = 1; j < nd1; j++) {
        if (d1[j] * d1[j - 1] > 0) { cur++; if (cur > best) best = cur; }
        else cur = 1;
    }
    F[0] = feat_mean(X, d);
    F[1] = feat_std(X, d);
    double mx1 = 0, mx2 = 0;
    for (int i = 0; i < nd1; i++) if (fabs(d1[i]) > mx1) mx1 = fabs(d1[i]);
    for (int i = 0; i < nd2; i++) if (fabs(d2[i]) > mx2) mx2 = fabs(d2[i]);
    F[2] = mx1;
    F[3] = m1 / nd1;
    F[4] = mx2;
    F[5] = nd2 ? m2 / nd2 : 0.0;
    F[6] = zc / (nd1 - 1);
    F[7] = h > 1 ? za / (h - 1) : 0.0;
    F[8] = h > 1 ? zb / (h - 1) : 0.0;
    F[9] = fabs(F[7] - F[8]);
    F[10] = h ? aa / h : 0.0;
    F[11] = h ? ab / h : 0.0;
    F[12] = fabs(F[10] - F[11]);
    F[13] = best;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x52 || wb[1] != 0x45 || wb[2] != 0x53 || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    if (nf < 1 || nf > MAXF || nw != 8L + 12L * nf) { fprintf(stderr, "bad weights size\n"); return 3; }
    float mu[MAXF], sd[MAXF], w[MAXF], bias;
    memcpy(mu, wb + 8, 4L * nf);
    memcpy(sd, wb + 8 + 4L * nf, 4L * nf);
    memcpy(w, wb + 8 + 8L * nf, 4L * nf);
    memcpy(&bias, wb + 8 + 12L * nf, 4);
    for (int i = 0; i < nf; i++) if (!(sd[i] > 0.0f)) sd[i] = 1.0f;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out = 0;
    double F[MAXF];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int)k > MAXD) { fprintf(stderr, "item too long\n"); return 3; }
        const unsigned char *r = x + pos + 4;
        pos += 4 + k;
        compute_features(r, (int)k, F);
        double s = bias;
        for (int j = 0; j < nf; j++) s += w[j] * ((F[j] - mu[j]) / sd[j]);
        out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```