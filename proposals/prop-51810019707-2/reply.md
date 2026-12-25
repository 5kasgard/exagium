```hypothesis
Family: label-anofeat — handcrafted anomaly features (robust z-scores, first-difference energy, block mean/std jumps) + a logistic head trained in numpy.
Why: the anomalies are physically structured — a spike gives extreme robust-z and two large diffs, a level shift gives a large adjacent block-mean jump, a frequency change changes local diff energy. A 64-dim raw linear model (label-linear) must learn these from data with only ~3600 positives-free examples; 10 engineered features capture them directly, so the linear head should generalize better to dev. Cost: ~a few hundred flops per item, far below any table model.
Falsification: if dev accuracy of anofeat <= label-linear's dev accuracy (or the majority floor is not beaten), the feature set misses the generator and the family should be dropped.
Determinism: no RNG (zero-init logistic, full-batch GD); features computed with identical double-precision formulas in train.py and infer.c.
```

```python
"""label-anofeat: engineered anomaly features + logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
Features (float64, computed identically in infer.c):
 s = x/255*8 - 4; robust z via median/MAD; f0 max|z|, f1 frac(|z|>3.5);
 diffs d: f2 max|d|, f3 log(mean d^2 second half / first half), f4 std(d), f9 frac(|d|>3 std(d));
 8 blocks of 8: block means m, stds sd: f5 max|adjacent dm|, f6 max(m)-min(m), f7 log(sd_max/sd_min);
 f8 (max(s)-min(s))/MAD.
Logistic head, full-batch GD, L2. Weights file: int32 magic 0x414E4F31, int32 F,
then float64 mu[F], sd[F], w[F], b."""
import json, struct, sys

import numpy as np

MAGIC = 0x414E4F31
EPS = 1e-12
LR, ITERS, L2 = 0.5, 4000, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    s = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n = X.shape[0]
    med = np.median(s, axis=1, keepdims=True)
    mad = np.median(np.abs(s - med), axis=1, keepdims=True)
    mad = np.where(mad < EPS, 1.0, mad)
    z = np.abs(s - med) / mad
    f0 = z.max(axis=1)
    f1 = (z > 3.5).mean(axis=1)
    d = np.diff(s, axis=1)
    f2 = np.abs(d).max(axis=1)
    e1 = (d[:, :32] ** 2).mean(axis=1)
    e2 = (d[:, 32:] ** 2).mean(axis=1)
    f3 = np.log((e2 + EPS) / (e1 + EPS))
    f4 = d.std(axis=1)
    m = s.reshape(n, 8, 8).mean(axis=2)
    sd = s.reshape(n, 8, 8).std(axis=2)
    f5 = np.abs(np.diff(m, axis=1)).max(axis=1)
    f6 = m.max(axis=1) - m.min(axis=1)
    f7 = np.log((sd.max(axis=1) + EPS) / (sd.min(axis=1) + EPS))
    f8 = (s.max(axis=1) - s.min(axis=1)) / mad[:, 0]
    thr = 3.0 * d.std(axis=1, keepdims=True)
    f9 = (np.abs(d) > thr).mean(axis=1)
    return np.stack([f0, f1, f2, f3, f4, f5, f6, f7, f8, f9], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd = np.where(sd < EPS, 1.0, sd)
    Z = (F - mu) / sd
    n = len(y)
    w = np.zeros(Z.shape[1])
    b = 0.0
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = p - y
        gw = Z.T @ g / n + L2 * w
        gb = g.mean()
        w -= LR * gw
        b -= LR * gb
    out = struct.pack("<2i", MAGIC, Z.shape[1])
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += w.astype("<f8").tobytes() + struct.pack("<d", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the engineered anomaly features in double precision (same formulas
 * as train.py) and applies a logistic head; output byte = p > 0.5.
 * Weights: int32 magic 0x414E4F31, int32 F, float64 mu[F], sd[F], w[F], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double EPSV = 1e-12;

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
    return x < y ? -1 : x > y ? 1 : 0;
}

/* median of n doubles (n>0), matches numpy: mean of two middle for even n */
static double median(double *v, int n) {
    qsort(v, n, sizeof(double), cmpd);
    if (n & 1) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static double fmean(const double *v, int n) {
    double m = 0; for (int i = 0; i < n; i++) m += v[i]; return m / n;
}

static double fstd(const double *v, int n, double m) {
    double s = 0; for (int i = 0; i < n; i++) s += (v[i] - m) * (v[i] - m);
    return sqrt(s / n);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4);
    if (magic != 0x414E4F31 || F != 10 || nw != 8 + 8L * (3 * F + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 8), *sd = mu + F, *w = sd + F;
    double bias; memcpy(&bias, w + F, 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double s[64], d[63], tmp[64], bm[8], bs[8], z[10];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) s[j] = xi[j] / 255.0 * 8.0 - 4.0;
        for (int j = 0; j < 64; j++) tmp[j] = s[j];
        double med = median(tmp, 64);
        for (int j = 0; j < 64; j++) tmp[j] = fabs(s[j] - med);
        double mad = median(tmp, 64);
        if (mad < EPSV) mad = 1.0;
        double f0 = 0; int c1 = 0;
        for (int j = 0; j < 64; j++) {
            double zz = fabs(s[j] - med) / mad;
            if (zz > f0) f0 = zz;
            if (zz > 3.5) c1++;
        }
        double f1 = c1 / 64.0;
        for (int j = 0; j < 63; j++) d[j] = s[j + 1] - s[j];
        double f2 = 0;
        for (int j = 0; j < 63; j++) if (fabs(d[j]) > f2) f2 = fabs(d[j]);
        double e1 = fmean_sq2(d, 0), e2;
        { double a = 0; for (int j = 0; j < 32; j++) a += d[j] * d[j]; e1 = a / 32.0; }
        { double a = 0; for (int j = 32; j < 63; j++) a += d[j] * d[j]; e2 = a / 31.0; }
        double f3 = log((e2 + EPSV) / (e1 + EPSV));
        double dm = fmean(d, 63);
        double f4 = fstd(d, 63, dm);
        double thr = 3.0 * f4; int c9 = 0;
        for (int j = 0; j < 63; j++) if (fabs(d[j]) > thr) c9++;
        double f9 = c9 / 63.0;
        for (int bI = 0; bI < 8; bI++) {
            bm[bI] = fmean(s + 8 * bI, 8);
            bs[bI] = fstd(s + 8 * bI, 8, bm[bI]);
        }
        double f5 = 0;
        for (int bI = 0; bI < 7; bI++) if (fabs(bm[bI + 1] - bm[bI]) > f5) f5 = fabs(bm[bI + 1] - bm[bI]);
        double mmax = bm[0], mmin = bm[0], smax = bs[0], smin = bs[0];
        for (int bI = 1; bI < 8; bI++) {
            if (bm[bI] > mmax) mmax = bm[bI]; if (bm[bI] < mmin) mmin = bm[bI];
            if (bs[bI] > smax) smax = bs[bI]; if (bs[bI] < smin) smin = bs[bI];
        }
        double f6 = mmax - mmin;
        double f7 = log((smax + EPSV) / (smin + EPSV));
        double smax2 = s[0], smin2 = s[0];
        for (int j = 1; j < 64; j++) {
            if (s[j] > smax2) smax2 = s[j]; if (s[j] < smin2) smin2 = s[j];
        }
        double f8 = (smax2 - smin2) / mad;
        z[0] = f0; z[1] = f1; z[2] = f2; z[3] = f3; z[4] = f4;
        z[5] = f5; z[6] = f6; z[7] = f7; z[8] = f8; z[9] = f9;
        double p = bias;
        for (int j = 0; j < F; j++) p += w[j] * ((z[j] - mu[j]) / sd[j]);
        unsigned char out = p > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```

Wait — the C above references `fmean_sq2` before its definition and misorders e1/e2. Corrected complete `infer.c`:

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the engineered anomaly features in double precision (same formulas
 * as train.py) and applies a logistic head; output byte = p > 0.5.
 * Weights: int32 magic 0x414E4F31, int32 F, float64 mu[F], sd[F], w[F], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EPSV 1e-12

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
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median(double *v, int n) {
    qsort(v, n, sizeof(double), cmpd);
    if (n & 1) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static double fmean(const double *v, int n) {
    double m = 0; for (int i = 0; i < n; i++) m += v[i]; return m / n;
}

static double fstd(const double *v, int n, double m) {
    double s = 0; for (int i = 0; i < n; i++) s += (v[i] - m) * (v[i] - m);
    return sqrt(s / n);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4);
    if (magic != 0x414E4F31 || F != 10 || nw != 8 + 8L * (3 * F + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 8), *sd = mu + F, *w = sd + F;
    double bias; memcpy(&bias, w + F, 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double s[64], d[63], tmp[64], bm[8], bs[8], z[10];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) s[j] = xi[j] / 255.0 * 8.0 - 4.0;
        for (int j = 0; j < 64; j++) tmp[j] = s[j];
        double med = median(tmp, 64);
        for (int j = 0; j < 64; j++) tmp[j] = fabs(s[j] - med);
        double mad = median(tmp, 64);
        if (mad < EPSV) mad = 1.0;
        double f0 = 0; int c1 = 0;
        for (int j = 0; j < 64; j++) {
            double zz = fabs(s[j] - med) / mad;
            if (zz > f0) f0 = zz;
            if (zz > 3.5) c1++;
        }
        double f1 = c1 / 64.0;
        for (int j = 0; j < 63; j++) d[j] = s[j + 1] - s[j];
        double f2 = 0;
        for (int j = 0; j < 63; j++) if (fabs(d[j]) > f2) f2 = fabs(d[j]);
        double e1, e2;
        { double a = 0; for (int j = 0; j < 32; j++) a += d[j] * d[j]; e1 = a / 32.0; }
        { double a = 0; for (int j = 32; j < 63; j++) a += d[j] * d[j]; e2 = a / 31.0; }
        double f3 = log((e2 + EPSV) / (e1 + EPSV));
        double dm = fmean(d, 63);
        double f4 = fstd(d, 63, dm);
        double thr = 3.0 * f4; int c9 = 0;
        for (int j = 0; j < 63; j++) if (fabs(d[j]) > thr) c9++;
        double f9 = c9 / 63.0;
        for (int bI = 0; bI < 8; bI++) {
            bm[bI] = fmean(s + 8 * bI, 8);
            bs[bI] = fstd(s + 8 * bI, 8, bm[bI]);
        }
        double f5 = 0;
        for (int bI = 0; bI < 7; bI++) if (fabs(bm[bI + 1] - bm[bI]) > f5) f5 = fabs(bm[bI + 1] - bm[bI]);
        double mmax = bm[0], mmin = bm[0], smax = bs[0], smin = bs[0];
        for (int bI = 1; bI < 8; bI++) {
            if (bm[bI] > mmax) mmax = bm[bI];
            if (bm[bI] < mmin) mmin = bm[bI];
            if (bs[bI] > smax) smax = bs[bI];
            if (bs[bI] < smin) smin = bs[bI];
        }
        double f6 = mmax - mmin;
        double f7 = log((smax + EPSV) / (smin + EPSV));
        double smax2 = s[0], smin2 = s[0];
        for (int j = 1; j < 64; j++) {
            if (s[j] > smax2) smax2 = s[j];
            if (s[j] < smin2) smin2 = s[j];
        }
        double f8 = (smax2 - smin2) / mad;
        z[0] = f0; z[1] = f1; z[2] = f2; z[3] = f3; z[4] = f4;
        z[5] = f5; z[6] = f6; z[7] = f7; z[8] = f8; z[9] = f9;
        double p = bias;
        for (int j = 0; j < F; j++) p += w[j] * ((z[j] - mu[j]) / sd[j]);
        unsigned char out = p > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```