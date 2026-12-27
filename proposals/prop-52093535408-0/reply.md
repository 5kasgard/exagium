```hypothesis
Family: label-featlog — fixed statistical anomaly features + balanced logistic regression.
The anomalies are defined by structure (a spike, a level shift, a frequency change), so features that
measure pointwise deviation from a robust centre (max |v - median|), dispersion of first differences,
high-frequency energy ratio mean(d^2)/var, lag-1 autocorrelation and max second difference separate the
classes far better than a linear model on raw bytes, which must learn these operators from data. All
features are computed with identical sequential double arithmetic in Python and C, so train/infer agree
bit-for-bit; a decision threshold tuned on the tuning split (last 20% of train.in) handles the 10%
imbalance, and training is deterministic full-batch gradient descent (no RNG). Inference is ~9 feature
passes over 64 bytes per item — cheaper per item than the table family's 64xW table lookups plus hidden
layer, and expected to beat label-linear's accuracy; if dev accuracy does not exceed label-linear's,
the hypothesis (that these handcrafted statistics capture the injected anomaly types) is refuted.
```

```python
"""label-featlog: fixed statistical anomaly features + balanced logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Features (computed with identical sequential double arithmetic in train.py and infer.c):
 max|v-median|, range, std(diff), mean|diff|, max|diff|, lag-1 autocorr, high-freq energy ratio,
 max 2nd difference, count(|v-median| > 3*std).  Decision threshold tuned on the tuning split
 (last 20% of train.in, file order), then the model is refit on all of train.
Weights: int32 magic 0x31414546, F, C=2, 0; float64 mu[F], sd[F], W[2][F], b[2], thr."""
import json, math, struct, sys

import numpy as np

F = 9
LR, ITERS, L2 = 0.5, 4000, 1e-3
MAGIC = 0x31414546


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(b):
    # must mirror infer.c exactly: sequential sums, same order
    n = len(b)
    v = [(b[i] - 127.5) * (8.0 / 255.0) for i in range(n)]
    m = 0.0
    for x in v:
        m += x
    m /= n
    var = 0.0
    for x in v:
        var += (x - m) * (x - m)
    var /= n
    sd = math.sqrt(var)
    s = sorted(v)
    med = (s[n // 2 - 1] + s[n // 2]) / 2.0
    d = [v[i + 1] - v[i] for i in range(n - 1)]
    nd = len(d)
    md = 0.0
    for x in d:
        md += x
    md /= nd
    vd = 0.0
    for x in d:
        vd += (x - md) * (x - md)
    vd /= nd
    f1 = 0.0
    for x in v:
        a = x - med
        if a < 0.0:
            a = -a
        if a > f1:
            f1 = a
    f2 = s[n - 1] - s[0]
    f3 = math.sqrt(vd)
    f4 = 0.0
    for x in d:
        f4 += (x if x >= 0.0 else -x)
    f4 /= nd
    f5 = 0.0
    for x in d:
        a = x if x >= 0.0 else -x
        if a > f5:
            f5 = a
    num = 0.0
    for i in range(n - 1):
        num += (v[i] - m) * (v[i + 1] - m)
    f6 = num / (nd * var) if var > 0.0 else 0.0
    e = 0.0
    for x in d:
        e += x * x
    f7 = (e / nd) / (var + 1e-9)
    f8 = 0.0
    for i in range(2, n):
        a = v[i] - v[i - 2]
        if a < 0.0:
            a = -a
        if a > f8:
            f8 = a
    f9 = 0
    for x in v:
        a = x - med
        if a < 0.0:
            a = -a
        if a > 3.0 * sd:
            f9 += 1
    return [f1, f2, f3, f4, f5, f6, f7, f8, float(f9)]


def fit(Xf, y, mu, sd):
    Z = ((Xf - mu) / sd)
    n = Z.shape[0]
    W = np.zeros((F, 2)); b = np.zeros(2)
    Y = np.eye(2)[y]
    npos = max(1, int((y == 1).sum())); nneg = max(1, int((y == 0).sum()))
    sw = np.where(y == 1, n / (2.0 * npos), n / (2.0 * nneg))
    for _ in range(ITERS):
        z = Z @ W + b
        z = z - z.max(axis=1, keepdims=True)
        P = np.exp(z); P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) * sw[:, None]
        gW = Z.T @ G / n + L2 * W
        gb = G.sum(axis=0) / n
        W -= LR * gW; b -= LR * gb
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = np.array([list(r) for r in recs], dtype=np.uint8)
    Xf = np.array([feats(row) for row in X], dtype=np.float64)
    mu = Xf.mean(axis=0)
    sd = Xf.std(axis=0)
    sd[sd < 1e-12] = 1.0
    # tuning split: last 20% of train.in, file order
    n = Xf.shape[0]
    cut = n - n // 5
    Wt, bt = fit(Xf[:cut], y[:cut], mu, sd)
    sco = ((Xf[cut:] - mu) / sd) @ Wt + bt
    marg = sco[:, 1] - sco[:, 0]
    yt = y[cut:]
    best_thr, best_acc = 0.0, -1.0
    thr = -1.0
    while thr <= 1.0:
        acc = float(((marg > thr).astype(np.int64) == yt).mean())
        if acc > best_acc:
            best_acc, best_thr = acc, thr
        thr += 0.02
    W, b = fit(Xf, y, mu, sd)
    out = struct.pack("<4i", MAGIC, F, 2, 0)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W.T.astype("<f8").tobytes() + b.astype("<f8").tobytes()
    out += struct.pack("<d", best_thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog: ./infer weights.bin in.rec N
 * Features identical (same order, doubles) to train.py; weights: int32 magic 0x31414546, F, C, 0;
 * float64 mu[F], sd[F], W[C][F], b[C], thr.  Output record: one byte, the predicted class. */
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

#define MAXD 4096

static void feats(const unsigned char *b, int n, double *f) {
    double v[MAXD], d[MAXD], s[MAXD];
    double m = 0.0, var = 0.0, med, md = 0.0, vd = 0.0;
    double f1 = 0.0, f4 = 0.0, f5 = 0.0, num = 0.0, e = 0.0, f8 = 0.0;
    int i, f9 = 0, nd = n - 1;
    for (i = 0; i < n; i++) { v[i] = ((double)b[i] - 127.5) * (8.0 / 255.0); m += v[i]; }
    m /= n;
    for (i = 0; i < n; i++) var += (v[i] - m) * (v[i] - m);
    var /= n;
    double sd = sqrt(var);
    memcpy(s, v, sizeof(double) * (size_t)n);
    qsort(s, n, sizeof(double), cmpd);
    med = (s[n / 2 - 1] + s[n / 2]) / 2.0;
    for (i = 0; i < nd; i++) d[i] = v[i + 1] - v[i];
    for (i = 0; i < nd; i++) md += d[i];
    md /= nd;
    for (i = 0; i < nd; i++) vd += (d[i] - md) * (d[i] - md);
    vd /= nd;
    for (i = 0; i < n; i++) { double a = v[i] - med; if (a < 0.0) a = -a; if (a > f1) f1 = a; }
    double f2 = s[n - 1] - s[0];
    double f3 = sqrt(vd);
    for (i = 0; i < nd; i++) f4 += (d[i] >= 0.0 ? d[i] : -d[i]);
    f4 /= nd;
    for (i = 0; i < nd; i++) { double a = d[i] >= 0.0 ? d[i] : -d[i]; if (a > f5) f5 = a; }
    for (i = 0; i < nd; i++) num += (v[i] - m) * (v[i + 1] - m);
    double f6 = var > 0.0 ? num / ((double)nd * var) : 0.0;
    for (i = 0; i < nd; i++) e += d[i] * d[i];
    double f7 = (e / nd) / (var + 1e-9);
    for (i = 2; i < n; i++) { double a = v[i] - v[i - 2]; if (a < 0.0) a = -a; if (a > f8) f8 = a; }
    for (i = 0; i < n; i++) { double a = v[i] - med; if (a < 0.0) a = -a; if (a > 3.0 * sd) f9++; }
    f[0] = f1; f[1] = f2; f[2] = f3; f[3] = f4; f[4] = f5;
    f[5] = f6; f[6] = f7; f[7] = f8; f[8] = (double)f9;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || wb[0] != 0x46 || wb[1] != 0x45 || wb[2] != 0x41 || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t Fi, Ci, zi;
    memcpy(&Fi, wb + 4, 4); memcpy(&Ci, wb + 8, 4); memcpy(&zi, wb + 12, 4);
    int F = Fi, C = Ci;
    if (F < 1 || F > 4096 || C != 2 || nw != 16L + 8L * (2 * (long)F + 2 * (long)F + 3)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 16), *sd = mu + F;
    const double *W = sd + F, *b = W + (long)C * F, *thr = b + C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * (size_t)F);
    double sc[2];
    unsigned char out;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != F * 0 + (int)k) { /* length checked below */ }
        if ((int)k < 2 || (int)k > MAXD) { fprintf(stderr, "item %ld bad length %u\n", i, k); return 3; }
        feats(xi, (int)k, fv);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++) s += W[(long)c * F + j] * ((fv[j] - mu[j]) / sd[j]);
            sc[c] = s;
        }
        out = (sc[1] - sc[0] > *thr) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```