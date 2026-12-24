```hypothesis
Family: label-anomfeat — a hand-crafted anomaly-feature + logistic-regression family (not in the existing list; distinct from table/GBDT/kNN/n-gram/WiSARD families).
Idea: the three anomaly types (spike, level shift, frequency change) are simple to detect with interpretable features that a raw-byte linear model cannot easily represent: robust z-score of max deviation from the median (spike), max normalized split-point mean difference (level shift), per-half periodogram peak ratio and high-frequency energy of the second difference (frequency change), plus basic shape stats (mean, sd, MAD, zero-crossing rate, lag-1 autocorr, skew-like extremes). A balanced-weight logistic regression on ~27 such standardized features should beat label-linear's raw-byte lookup table well above the ~89.5% majority floor, since the injected anomalies are strong (±8 sd, +6 sd) and synthetic.
Cost: ~27 feature ops + 27 MACs per 64-byte item, comparable to or cheaper per item than the 64*256-entry table lookups.
Falsification: if dev accuracy of this family is ≤ label-linear's dev accuracy (or fails the reproduce byte-identity gate), the engineered features do not capture the injected anomalies better than the learned per-byte table and the family should be dropped.
```

```python
"""label-anomfeat: hand-crafted anomaly features + balanced logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features (27) per 64-byte window, computed identically in infer.c: robust deviation,
diff stats, split-point scan, lag-1 autocorr, zero-crossings, 8-bin periodogram, half-spectrum ratio.
Weights: int32 magic 0x31414641, int32 nf, float32 mu[nf], sd[nf], W[nf], b."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x31414641
NF = 27
STEPS, LR, L2 = 4000, 0.03, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def _best_peak(y):
    yy = y - y.mean()
    e = float(np.dot(yy, yy)) + 1e-12
    b = 0.0
    for k in range(1, 9):
        ang = 2.0 * math.pi * k * np.arange(len(y)) / len(y)
        p = (float(np.dot(y, np.cos(ang))) ** 2 + float(np.dot(y, np.sin(ang))) ** 2) / e
        if p > b:
            b = p
    return b


def feat_row(x):
    f = np.zeros(NF)
    m, sd = float(x.mean()), float(x.std())
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    f[0], f[1], f[2], f[3], f[4], f[5] = m, sd, float(x.min()), float(x.max()), med, mad
    f[6] = float(np.abs(x - med).max()) / (1.4826 * mad + 1e-3)
    d = np.diff(x)
    f[7] = float(np.abs(d).max())
    f[8] = float(d.std())
    f[9] = float(np.abs(d).mean())
    f[10] = float(np.abs(np.diff(x, 2)).max()) / (sd + 1e-6)
    f[11], f[12] = float(x[:32].mean()), float(x[32:].mean())
    f[13] = abs(f[12] - f[11]) / (sd + 1e-6)
    s = x - m
    f[14] = float(np.sum(s[:-1] * s[1:] < 0)) / 63.0
    f[15] = float(np.dot(s[:-1], s[1:])) / (float(np.dot(s, s)) + 1e-12)
    cs, ss = np.cumsum(x), np.cumsum(x * x)
    best, bt = 0.0, 0.0
    for sp in range(8, 57):
        m1 = cs[sp - 1] / sp
        m2 = (cs[63] - cs[sp - 1]) / (64 - sp)
        v1 = ss[sp - 1] - sp * m1 * m1
        v2 = (ss[63] - ss[sp - 1]) - (64 - sp) * m2 * m2
        sc = abs(m2 - m1) / math.sqrt(v1 / sp + v2 / (64 - sp) + 1e-6)
        if sc > best:
            best, bt = sc, sp / 64.0
    f[16], f[17] = best, bt
    e = float(np.dot(s, s)) + 1e-12
    for k in range(1, 9):
        ang = 2.0 * math.pi * k * np.arange(64) / 64.0
        f[17 + k] = (float(np.dot(x, np.cos(ang))) ** 2 + float(np.dot(x, np.sin(ang))) ** 2) / e
    f[26] = math.log((_best_peak(x[:32]) + 1e-6) / (_best_peak(x[32:]) + 1e-6))
    return f


def main():
    json.load(open(sys.argv[1]))  # card read for contract compliance
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    XD = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = XD.shape[0]
    F = np.stack([feat_row(XD[i]) for i in range(n)])
    mu = F.mean(axis=0)
    sdv = F.std(axis=0)
    sdv[sdv < 1e-6] = 1.0
    Z = (F - mu) / sdv
    n1 = int(y.sum())
    wp = n / (2.0 * max(n1, 1))
    wn = n / (2.0 * max(n - n1, 1))
    w = np.where(y == 1, wp, wn)
    W = np.zeros(NF)
    b = 0.0
    mw = np.zeros(NF); vw = np.zeros(NF); mb = 0.0; vb = 0.0
    for t in range(1, STEPS + 1):
        z = Z @ W + b
        p = 1.0 / (1.0 + np.exp(-z))
        g = w * (p - y) / n
        gw = Z.T @ g + L2 * W
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (math.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<ii", MAGIC, NF)
    out += mu.astype("<f4").tobytes() + sdv.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anomfeat: ./infer weights.bin in.rec N
 * Reads N records of 64 bytes each, writes N one-byte class records (0/1).
 * Weights: int32 magic 0x31414641, int32 nf, float32 mu[nf], sd[nf], W[nf], b. Feature code
 * mirrors train.py exactly (same formulas, double precision). */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median_of(const double *v, int n) {
    double t[64];
    memcpy(t, v, sizeof(double) * n);
    qsort(t, n, sizeof(double), cmpd);
    return (t[n / 2 - 1] + t[n / 2]) / 2.0;
}

static double best_peak(const double *y, int n) {
    double m = 0.0, e = 0.0, b = 0.0;
    for (int i = 0; i < n; i++) m += y[i];
    m /= n;
    for (int i = 0; i < n; i++) e += (y[i] - m) * (y[i] - m);
    e += 1e-12;
    for (int k = 1; k <= 8; k++) {
        double c = 0.0, s = 0.0;
        for (int i = 0; i < n; i++) {
            double a = 2.0 * M_PI * k * i / n;
            c += y[i] * cos(a); s += y[i] * sin(a);
        }
        double p = (c * c + s * s) / e;
        if (p > b) b = p;
    }
    return b;
}

static void features(const unsigned char *buf, const double *mu, const double *sd, const double *W, double b, int *label) {
    double x[64];
    for (int i = 0; i < 64; i++) x[i] = buf[i] * (8.0 / 255.0) - 4.0;
    double f[27] = {0};
    double m = 0.0, var = 0.0, mn = x[0], mx = x[0];
    for (int i = 0; i < 64; i++) m += x[i];
    m /= 64.0;
    for (int i = 0; i < 64; i++) {
        var += (x[i] - m) * (x[i] - m);
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
    }
    var /= 64.0;
    double sdv = sqrt(var);
    double med = median_of(x, 64);
    double ad[64];
    for (int i = 0; i < 64; i++) ad[i] = fabs(x[i] - med);
    double mad = median_of(ad, 64);
    double mxd = 0.0;
    for (int i = 0; i < 64; i++) if (ad[i] > mxd) mxd = ad[i];
    f[0] = m; f[1] = sdv; f[2] = mn; f[3] = mx; f[4] = med; f[5] = mad;
    f[6] = mxd / (1.4826 * mad + 1e-3);
    double dmax = 0.0, dsum = 0.0, dsum2 = 0.0, ddmax = 0.0;
    for (int i = 0; i < 63; i++) {
        double d = x[i + 1] - x[i];
        if (fabs(d) > dmax) dmax = fabs(d);
        dsum += d; dsum2 += d * d;
    }
    double dmean = dsum / 63.0;
    f[7] = dmax;
    f[8] = sqrt(dsum2 / 63.0 - dmean * dmean);
    f[9] = dsum >= 0 ? (dmax > 0 ? fabs(d) : 0) : 0; /* replaced below */
    { double asum = 0.0; for (int i = 0; i < 63; i++) asum += fabs(x[i + 1] - x[i]); f[9] = asum / 63.0; }
    for (int i = 1; i < 63; i++) {
        double dd = fabs(x[i + 1] - 2 * x[i] + x[i - 1]);
        if (dd > ddmax) ddmax = dd;
    }
    f[10] = ddmax / (sdv + 1e-6);
    double m1 = 0.0, m2 = 0.0;
    for (int i = 0; i < 32; i++) m1 += x[i];
    for (int i = 32; i < 64; i++) m2 += x[i];
    m1 /= 32.0; m2 /= 32.0;
    f[11] = m1; f[12] = m2;
    f[13] = fabs(m2 - m1) / (sdv + 1e-6);
    int zc = 0;
    double num = 0.0, den = 0.0;
    for (int i = 0; i < 64; i++) {
        double s = x[i] - m;
        if (i < 63) {
            if (s * (x[i + 1] - m) < 0) zc++;
            num += s * (x[i + 1] - m);
        }
        den += s * s;
    }
    f[14] = zc / 63.0;
    f[15] = num / (den + 1e-12);
    double cs[64], ss[64];
    cs[0] = x[0]; ss[0] = x[0] * x[0];
    for (int i = 1; i < 64; i++) { cs[i] = cs[i - 1] + x[i]; ss[i] = ss[i - 1] + x[i] * x[i]; }
    double best = 0.0, bt = 0.0;
    for (int sp = 8; sp <= 56; sp++) {
        double a1 = cs[sp - 1] / sp, a2 = (cs[63] - cs[sp - 1]) / (64 - sp);
        double v1 = ss[sp - 1] - sp * a1 * a1;
        double v2 = (ss[63] - ss[sp - 1]) - (64 - sp) * a2 * a2;
        double sc = fabs(a2 - a1) / sqrt(v1 / sp + v2 / (64 - sp) + 1e-6);
        if (sc > best) { best = sc; bt = sp / 64.0; }
    }
    f[16] = best; f[17] = bt;
    double e = den + 1e-12;
    for (int k = 1; k <= 8; k++) {
        double c = 0.0, s = 0.0;
        for (int i = 0; i < 64; i++) {
            double a = 2.0 * M_PI * k * i / 64.0;
            c += x[i] * cos(a); s += x[i] * sin(a);
        }
        f[17 + k] = (c * c + s * s) / e;
    }
    f[26] = log((best_peak(x, 32) + 1e-6) / (best_peak(x + 32, 32) + 1e-6));
    double sc = b;
    for (int j = 0; j < 27; j++) sc += ((f[j] - mu[j]) / sd[j]) * W[j];
    *label = sc > 0.0 ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw = 0, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || (wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24) != 0x31414641) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    if (nf != 27 || nw != 8 + 4L * (3L * nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *fl = (const float *)(wb + 8);
    const float *mu = fl, *sd = mu + nf, *W = sd + nf;
    double b = W[nf];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out[1];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        int lab;
        features(x + pos + 4, mu, sd, W, b, &lab);
        out[0] = (unsigned char)lab;
        put_rec(stdout, out, 1);
        pos += 4 + k;
    }
    return 0;
}
```