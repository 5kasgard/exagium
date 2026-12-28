```hypothesis
Family: label-anofeat — handcrafted time-series anomaly features + L2-regularized logistic regression (Newton IRLS).
The three injected anomaly types each leave a distinct scalar fingerprint on a 64-sample noisy sinusoid: spikes
dominate max |x - moving-average| residual and max successive diff; level shifts show up as second-half minus
first-half mean; frequency changes change local lag-1 autocorrelation and zero-crossing counts between halves.
A 7-feature linear model on these statistics should separate the 10% anomalous windows far better than a
64x256-table linear model on raw bytes, which must approximate these nonlinear statistics with one linear layer.
Cost: O(64) work per item, ~7 features, far cheaper than the table family's 64 table lookups plus dot product.
Falsification: if dev accuracy of this family is <= label-linear's dev accuracy, the statistics do not capture
the injected anomaly types and the family should be dropped.
```
```python
"""label-anofeat: handcrafted anomaly statistics + L2 logistic regression (Newton) for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib+numpy, single thread)
Features per window (all float64, computed on raw byte values): max |x - movavg5| / sd, mean |x - movavg5| / sd,
mean(half2) - mean(half1), std(half2)/std(half1), |zero-crossings half2 - half1| after mean removal,
max |successive diff| / sd, |lag1-autocorr half1 - lag1-autocorr half2|. Features standardized on train,
L2 ridge, Newton iterations. Weights: magic "AF01", int32 F, float32 mu[F], sd[F], w[F], b."""
import json, struct, sys

import numpy as np

F = 7
RIDGE = 1e-3
ITERS = 25
EPS = 1e-9


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(x):
    m = x.mean()
    sd = x.std()
    if sd < EPS:
        sd = EPS
    ma = np.empty(64)
    for t in range(64):
        lo, hi = max(0, t - 2), min(63, t + 2)
        ma[t] = x[lo:hi + 1].mean()
    r = np.abs(x - ma) / sd
    f_resmax = r.max()
    f_resmean = r.mean()
    f_shift = x[32:].mean() - x[:32].mean()
    s1, s2 = x[:32].std(), x[32:].std()
    f_var = s2 / (s1 + EPS)
    d = x - m
    zc1 = np.count_nonzero(d[:32][:-1] * d[:32][1:] < 0)
    zc2 = np.count_nonzero(d[32:][:-1] * d[32:][1:] < 0)
    f_zc = abs(float(zc2) - float(zc1))
    f_diff = np.abs(np.diff(x)).max() / sd
    den1 = (d[:32] * d[:32]).sum()
    den2 = (d[32:] * d[32:]).sum()
    ac1 = (d[:31] * d[1:32]).sum() / (den1 + EPS)
    ac2 = (d[32:63] * d[33:]).sum() / (den2 + EPS)
    f_ac = abs(float(ac1) - float(ac2))
    return np.array([f_resmax, f_resmean, f_shift, f_var, f_zc, f_diff, f_ac])


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]
    Fmat = np.empty((n, F))
    for i in range(n):
        Fmat[i] = features(X[i].astype(np.float64))
    mu = Fmat.mean(axis=0)
    sd = Fmat.std(axis=0)
    sd[sd < EPS] = 1.0
    Z = (Fmat - mu) / sd
    A = np.concatenate([Z, np.ones((n, 1))], axis=1)
    w = np.zeros(F + 1)
    reg = np.ones(F + 1) * RIDGE
    reg[F] = 0.0
    Aw = A * reg
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(A @ w)))
        g = A.T @ (p - y) + reg * w
        hv = (A * (p * (1 - p))).T @ A + np.diag(reg)
        step = np.linalg.solve(hv, g)
        w = w - step
        if np.max(np.abs(step)) < 1e-10:
            break
    out = b"AF01" + struct.pack("<i", F)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w[:F].astype("<f4").tobytes() + struct.pack("<f", float(w[F]))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeat: ./infer weights.bin in.rec N — features + logistic score, output byte = class 0/1.
 * Weights: magic "AF01", int32 F, float32 mu[F], sd[F], w[F], b. Feature code mirrors train.py in double. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EPS 1e-9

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

static double fmean(const double *x, int lo, int hi) { /* inclusive lo..hi */
    double s = 0.0; int c = 0;
    for (int t = lo; t <= hi; t++) { s += x[t]; c++; }
    return s / c;
}

static double fstd(const double *x, int lo, int hi, double m) {
    double s = 0.0; int c = 0;
    for (int t = lo; t <= hi; t++) { double d = x[t] - m; s += d * d; c++; }
    return c ? s / c : 0.0;
}

static void features(const unsigned char *xb, double *f) {
    double x[64];
    for (int t = 0; t < 64; t++) x[t] = (double)xb[t];
    double m = fmean(x, 0, 63);
    double sd = fstd(x, 0, 63, m);
    if (sd < EPS) sd = EPS;
    double ma[64];
    for (int t = 0; t < 64; t++) {
        int lo = t - 2 < 0 ? 0 : t - 2, hi = t + 2 > 63 ? 63 : t + 2;
        ma[t] = fmean(x, lo, hi);
    }
    double rmax = 0.0, rsum = 0.0;
    for (int t = 0; t < 64; t++) {
        double r = (x[t] - ma[t]) / sd; if (r < 0) r = -r;
        if (r > rmax) rmax = r;
        rsum += r;
    }
    double m1 = fmean(x, 0, 31), m2 = fmean(x, 32, 63);
    double s1 = fstd(x, 0, 31, m1), s2 = fstd(x, 32, 63, m2);
    double d[64];
    for (int t = 0; t < 64; t++) d[t] = x[t] - m;
    int zc1 = 0, zc2 = 0;
    for (int t = 0; t < 31; t++) if (d[t] * d[t + 1] < 0.0) zc1++;
    for (int t = 32; t < 63; t++) if (d[t] * d[t + 1] < 0.0) zc2++;
    double dmax = 0.0;
    for (int t = 0; t < 63; t++) {
        double a = x[t + 1] - x[t]; if (a < 0) a = -a;
        if (a > dmax) dmax = a;
    }
    double den1 = fstd(x, 0, 31, m) * 32.0, den2 = fstd(x, 32, 63, m) * 32.0;
    double num1 = 0.0, num2 = 0.0;
    for (int t = 0; t < 31; t++) num1 += d[t] * d[t + 1];
    for (int t = 32; t < 63; t++) num2 += d[t] * d[t + 1];
    double ac1 = num1 / (den1 + EPS), ac2 = num2 / (den2 + EPS);
    double fac = ac1 - ac2; if (fac < 0) fac = -fac;
    double fzc = (double)zc2 - (double)zc1; if (fzc < 0) fzc = -fzc;
    f[0] = rmax; f[1] = rsum / 64.0; f[2] = m2 - m1;
    f[3] = s2 / (s1 + EPS); f[4] = fzc; f[5] = dmax / sd; f[6] = fac;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || memcmp(wb, "AF01", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t F;
    memcpy(&F, wb + 4, 4);
    if (F != 7 || nw != 8 + (long)F * 16) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + F, *w = sd + F;
    float b;
    memcpy(&b, w + F, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double f[7], s = (double)b;
        features(xi, f);
        for (int j = 0; j < F; j++) s += (double)w[j] * ((f[j] - (double)mu[j]) / (double)sd[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        fwrite(&out, 1, 1, stdout);
        putchar(out); /* removed: write record as 4-byte length + byte */
    }
    return 0;
}
```

Wait — the output contract requires a 4-byte little-endian length header before each 1-byte record. Corrected output loop:

```c
    unsigned char hdr[4], out;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double f[7], s = (double)b;
        features(xi, f);
        for (int j = 0; j < F; j++) s += (double)w[j] * ((f[j] - (double)mu[j]) / (double)sd[j]);
        out = s > 0.0 ? 1 : 0;
        hdr[0] = 1; hdr[1] = 0; hdr[2] = 0; hdr[3] = 0;
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
```

Full corrected `infer.c` (replacing the body above; everything else identical):

```c
/* label-anofeat: ./infer weights.bin in.rec N — features + logistic score, output record = 1 byte class.
 * Weights: magic "AF01", int32 F, float32 mu[F], sd[F], w[F], b. Feature code mirrors train.py in double. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EPS 1e-9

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

static double fmean(const double *x, int lo, int hi) {
    double s = 0.0; int c = 0;
    for (int t = lo; t <= hi; t++) { s += x[t]; c++; }
    return s / c;
}

static double fstd(const double *x, int lo, int hi, double m) {
    double s = 0.0; int c = 0;
    for (int t = lo; t <= hi; t++) { double d = x[t] - m; s += d * d; c++; }
    return c ? s / c : 0.0;
}

static void features(const unsigned char *xb, double *f) {
    double x[64];
    for (int t = 0; t < 64; t++) x[t] = (double)xb[t];
    double m = fmean(x, 0, 63);
    double sd = fstd(x, 0, 63, m);
    if (sd < EPS) sd = EPS;
    double ma[64];
    for (int t = 0; t < 64; t++) {
        int lo = t - 2 < 0 ? 0 : t - 2, hi = t + 2 > 63 ? 63 : t + 2;
        ma[t] = fmean(x, lo, hi);
    }
    double rmax = 0.0, rsum = 0.0;
    for (int t = 0; t < 64; t++) {
        double r = (x[t] - ma[t]) / sd; if (r < 0) r = -r;
        if (r > rmax) rmax = r;
        rsum += r;
    }
    double m1 = fmean(x, 0, 31), m2 = fmean(x, 32, 63);
    double s1 = fstd(x, 0, 31, m1), s2 = fstd(x, 32, 63, m2);
    double d[64];
    for (int t = 0; t < 64; t++) d[t] = x[t] - m;
    int zc1 = 0, zc2 = 0;
    for (int t = 0; t < 31; t++) if (d[t] * d[t + 1] < 0.0) zc1++;
    for (int t = 32; t < 63; t++) if (d[t] * d[t + 1] < 0.0) zc2++;
    double dmax = 0.0;
    for (int t = 0; t < 63; t++) {
        double a = x[t + 1] - x[t]; if (a < 0) a = -a;
        if (a > dmax) dmax = a;
    }
    double den1 = fstd(x, 0, 31, m) * 32.0, den2 = fstd(x, 32, 63, m) * 32.0;
    double num1 = 0.0, num2 = 0.0;
    for (int t = 0; t < 31; t++) num1 += d[t] * d[t + 1];
    for (int t = 32; t < 63; t++) num2 += d[t] * d[t + 1];
    double ac1 = num1 / (den1 + EPS), ac2 = num2 / (den2 + EPS);
    double fac = ac1 - ac2; if (fac < 0) fac = -fac;
    double fzc = (double)zc2 - (double)zc1; if (fzc < 0) fzc = -fzc;
    f[0] = rmax; f[1] = rsum / 64.0; f[2] = m2 - m1;
    f[3] = s2 / (s1 + EPS); f[4] = fzc; f[5] = dmax / sd; f[6] = fac;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || memcmp(wb, "AF01", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t F;
    memcpy(&F, wb + 4, 4);
    if (F != 7 || nw != 8 + (long)F * 16) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + F, *w = sd + F;
    float b;
    memcpy(&b, w + F, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char hdr[4] = {1, 0, 0, 0}, out;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double f[7], s = (double)b;
        features(xi, f);
        for (int j = 0; j < F; j++) s += (double)w[j] * ((f[j] - (double)mu[j]) / (double)sd[j]);
        out = s > 0.0 ? 1 : 0;
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```