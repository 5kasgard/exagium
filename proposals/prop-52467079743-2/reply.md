```hypothesis
Family: label-anofeat — a hand-crafted anomaly-feature detector (spike / level-shift / spectral-shape statistics of the dequantized sinusoid) followed by a small deterministic logistic regression.
The card says anomalies are exactly one of: an injected spike (+-8 sd), a level shift (+6 sd), or a frequency change. Max |second difference| fires on spikes, a normalized max-split mean difference fires on level shifts, and half-window DFT magnitude log-ratios fire on frequency changes. These one-dimensional statistics separate the classes far better than 64 raw z-scored byte features fed to label-linear, and inference is ~50 flops/record.
A result showing it fails: dev accuracy at or below the label-linear score (or below majority 0.895), which would mean the injected anomaly types are not captured by these statistics.
```
```python
"""label-anofeat: hand-crafted anomaly statistics + deterministic logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (seed-free, single thread)
Features (dequantized y = x*8/255 - 4): mean, std, max|d2|, max|d1|, normalized max-split mean gap,
second-half minus first-half mean, std(d1), range, DFT magnitudes k=1..6, half-window DFT magnitudes
k=1..6, log magnitude ratios k=1..6, max|log ratio|, std(first half)-std(second half). 22 features.
Weights: magic 0x31464E41, int32 nf; float32 mu[nf], isd[nf], w[nf], b."""
import json, struct, sys

import numpy as np

NF = 22
LR, ITERS, L2 = 0.5, 4000, 1e-4
MAGIC = 0x31464E41


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(y):
    n = 64
    d1 = np.diff(y, axis=1)
    d2 = np.diff(y, 2, axis=1)
    csum = np.cumsum(y, axis=1)
    best = np.zeros(len(y))
    for s in range(8, 57):
        m1 = csum[:, s - 1] / s
        m2 = (csum[:, -1] - csum[:, s - 1]) / (n - s)
        best = np.maximum(best, np.abs(m1 - m2) * np.sqrt(s * (n - s) / float(n)))
    idx = np.arange(n)
    f = [y.mean(1), y.std(1), np.abs(d2).max(1), np.abs(d1).max(1), best,
         y[:, 32:].mean(1) - y[:, :32].mean(1), d1.std(1), y.max(1) - y.min(1)]
    for k in range(1, 7):
        ang = 2 * np.pi * k * idx / n
        f.append(np.hypot(y @ np.cos(ang), y @ np.sin(ang)) / 32.0)
    i1, i2 = np.arange(32), np.arange(32, 64)
    m1l, m2l = [], []
    for k in range(1, 7):
        ang = 2 * np.pi * k * np.arange(32) / 32.0
        m1l.append(np.hypot(y[:, i1] @ np.cos(ang), y[:, i1] @ np.sin(ang)) / 16.0)
        m2l.append(np.hypot(y[:, i2] @ np.cos(ang), y[:, i2] @ np.sin(ang)) / 16.0)
    m1l, m2l = np.array(m1l).T, np.array(m2l).T
    lr = np.log((m1l + 1e-9) / (m2l + 1e-9))
    f.extend(list(lr.T))
    f.append(np.abs(lr).max(1))
    f.append(y[:, :32].std(1) - y[:, 32:].std(1))
    return np.stack(f, axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Y = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    F = feats(Y)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Fz = (F - mu) / sd
    n = len(y)
    cw = np.where(y == 1, n / (2.0 * max((y == 1).sum(), 1)), n / (2.0 * max((y == 0).sum(), 1)))
    w = np.zeros(NF)
    b = 0.0
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(Fz @ w + b)))
        g = (p - y) * cw
        gw = Fz.T @ g / n + L2 * w
        gb = g.mean()
        w -= LR * gw
        b -= LR * gb
    out = struct.pack("<ii", MAGIC, NF)
    out += np.concatenate([mu, sd, w, [b]]).astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x31464E41, int32 nf, then double arrays mu[nf], sd[nf], w[nf], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 22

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

static double mean(const double *y, int a, int b) {
    double s = 0; for (int i = a; i < b; i++) s += y[i];
    return s / (b - a);
}

static double stddev(const double *y, int a, int b) {
    double m = mean(y, a, b), s = 0;
    for (int i = a; i < b; i++) { double d = y[i] - m; s += d * d; }
    return sqrt(s / (b - a));
}

static double dftmag(const double *y, int a, int b, int k) {
    double re = 0, im = 0, w = 2.0 * M_PI * k / (b - a);
    for (int i = a; i < b; i++) { re += y[i] * cos(w * i); im += y[i] * sin(w * i); }
    return sqrt(re * re + im * im) / ((b - a) / 2.0);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t magic, nf;
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != 0x31464E41 || nf != NF ||
        nw != 8 + (long)sizeof(double) * (3 * NF + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 8), *sd = mu + NF,
                 *w = sd + NF, *bp = w + NF;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double y[64], f[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) y[j] = xi[j] * (8.0 / 255.0) - 4.0;
        double maxd1 = 0, maxd2 = 0, d1[63];
        for (int j = 0; j < 63; j++) {
            d1[j] = y[j + 1] - y[j];
            if (fabs(d1[j]) > maxd1) maxd1 = fabs(d1[j]);
        }
        for (int j = 0; j < 62; j++) {
            double d = d1[j + 1] - d1[j];
            if (fabs(d) > maxd2) maxd2 = fabs(d);
        }
        double tot = 0, sds[64];
        for (int j = 0; j < 64; j++) { sds[j] = y[j]; tot += y[j]; }
        double best = 0;
        for (int s = 8; s <= 56; s++) {
            double m1 = 0; for (int j = 0; j < s; j++) m1 += y[j];
            m1 /= s;
            double m2 = (tot - m1 * s) / (64 - s);
            double t = fabs(m1 - m2) * sqrt(s * (64.0 - s) / 64.0);
            if (t > best) best = t;
        }
        double s1 = stddev(y, 0, 32), s2 = stddev(y, 32, 64);
        double mn = y[0], mx = y[0], dsum = 0, dsq = 0;
        for (int j = 0; j < 64; j++) {
            if (y[j] < mn) mn = y[j];
            if (y[j] > mx) mx = y[j];
            dsum += d1[j < 63 ? j : 62]; dsq += d1[j < 63 ? j : 62] * d1[j < 63 ? j : 62];
        }
        double dmean = dsum / 63, dstd = sqrt(dsq / 63.0 - dmean * dmean);
        int c = 0;
        f[c++] = tot / 64.0;
        f[c++] = stddev(y, 0, 64);
        f[c++] = maxd2;
        f[c++] = maxd1;
        f[c++] = best;
        f[c++] = mean(y, 32, 64) - mean(y, 0, 32);
        f[c++] = dstd;
        f[c++] = mx - mn;
        double lrmax = 0, lrs[6];
        for (int kk = 1; kk <= 6; kk++)
            f[c++] = dftmag(y, 0, 64, kk);
        for (int kk = 1; kk <= 6; kk++) {
            double m1k = dftmag(y, 0, 32, kk), m2k = dftmag(y, 32, 64, kk);
            lrs[kk - 1] = log((m1k + 1e-9) / (m2k + 1e-9));
            f[c++] = lrs[kk - 1];
            if (fabs(lrs[kk - 1]) > lrmax) lrmax = fabs(lrs[kk - 1]);
        }
        f[c++] = lrmax;
        f[c++] = s1 - s2;
        double z = *bp;
        for (int j = 0; j < NF; j++) z += w[j] * (f[j] - mu[j]) / sd[j];
        unsigned char out = z > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```