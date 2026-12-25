```hypothesis
Family: label-anomfeat — a handcrafted feature extractor + logistic regression for anomaly windows.
The three anomaly types are simple signal events: an isolated spike shows up as a huge second difference,
a level shift as a first-half vs second-half mean difference, and a frequency change as a change in
zero-crossing rate / lag-1 autocorrelation / local std between halves. A 15-feature vector (means, stds,
half-window contrasts, max |2nd difference|, max/mean |diff|, zero-crossing counts and contrast, range,
linear slope, per-half autocorrelation, diff-std contrast) captures all three mechanisms directly, so a
linear model on these features should beat a linear model on raw z-scored bytes, which must learn the
same detectors implicitly. Export is just 15 floats of params, so inference is far cheaper per item than
the table scan (one pass over 64 bytes, no 256-entry lookups). Falsification: if dev accuracy of this
family is <= label-linear's on the same split, the features are not capturing the injected anomaly types
and the family should be dropped.
```

```python
"""label-anomfeat: handcrafted anomaly features + L2 logistic regression for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed-free full-batch Adam)
Features (decoded x = b*8/255 - 4): mean, std, second-half minus first-half mean and std, max |2nd diff|,
max and mean |1st diff|, zero-crossing contrast (2nd half minus 1st half) and total, max |x|, range,
linear slope, lag-1 autocorrelation of each half, 1st-diff std contrast. 15 features, standardized with
training stats; class 1 iff score > 0.
Weights file: int32 magic 0x31464E41, int32 nf; float32 mu[nf], isd[nf], w[nf], b."""
import json, struct, sys

import numpy as np

LR, L2, STEPS = 0.05, 1e-3, 4000


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Xb):
    x = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    m0 = x.mean(1, keepdims=True)
    s = x - m0
    d1 = np.diff(x, axis=1)
    zc = s[:, 1:] * s[:, :-1] < 0
    f = []
    f.append(x.mean(1))
    f.append(x.std(1))
    f.append(x[:, 32:].mean(1) - x[:, :32].mean(1))
    f.append(x[:, 32:].std(1) - x[:, :32].std(1))
    sd2 = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]
    f.append(np.abs(sd2).max(1))
    f.append(np.abs(d1).max(1))
    f.append(np.abs(d1).mean(1))
    f.append(zc[:, 32:].sum(1) - zc[:, :31].sum(1))
    f.append(zc.sum(1).astype(np.float64))
    f.append(np.abs(x).max(1))
    f.append(x.max(1) - x.min(1))
    t = np.arange(64.0)
    f.append(((x - m0) * (t - 31.5)).sum(1) / ((t - 31.5) ** 2).sum())
    for a in (0, 32):
        v = x[:, a:a + 32]
        vm = v.mean(1, keepdims=True)
        num = ((v[:, :-1] - vm) * (v[:, 1:] - vm)).sum(1)
        den = ((v - vm) ** 2).sum(1)
        f.append(np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0))
    f.append(d1[:, 32:].std(1) - d1[:, :31].std(1))
    return np.stack(f, axis=1)


def main():
    json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(Xb)
    nf = F.shape[1]
    mu = F.mean(0)
    sd = F.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    isd = 1.0 / sd
    Z = (F - mu) * isd
    w = np.zeros(nf)
    b = 0.0
    mw = np.zeros(nf); vw = np.zeros(nf)
    mb = 0.0; vb = 0.0
    n = len(y)
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        gw = Z.T @ (p - y) / n + L2 * w
        gb = (p - y).sum() / n
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<2i", 0x31464E41, nf)
    out += mu.astype("<f4").tobytes() + isd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anomfeat: ./infer weights.bin in.rec N — 15 handcrafted features + logistic score, class 1 iff > 0.
 * Weights: int32 magic 0x31464E41, int32 nf; float32 mu[nf], isd[nf], w[nf], b. Input records are 64 bytes. */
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

#define NF 15

static double fmean(const double *v, int n) { double s = 0; for (int i = 0; i < n; i++) s += v[i]; return s / n; }

static double fstd(const double *v, int n) {
    double m = fmean(v, n), s = 0;
    for (int i = 0; i < n; i++) { double d = v[i] - m; s += d * d; }
    return sqrt(s / n);
}

static double FAC(const double *v, int n) { /* lag-1 autocorrelation of an n-sample half */
    double m = fmean(v, n), num = 0, den = 0;
    for (int i = 0; i < n; i++) { double d = v[i] - m; den += d * d; }
    for (int i = 0; i + 1 < n; i++) num += (v[i] - m) * (v[i + 1] - m);
    return den > 0 ? num / den : 0.0;
}

static void feats(const unsigned char *xb, double *f) {
    double x[64], s[64], d1[63];
    for (int t = 0; t < 64; t++) x[t] = xb[t] * (8.0 / 255.0) - 4.0;
    double m0 = fmean(x, 64);
    for (int t = 0; t < 64; t++) s[t] = x[t] - m0;
    for (int t = 0; t < 63; t++) d1[t] = x[t + 1] - x[t];
    double spk = 0, dmax = 0, dabs = 0, maxabs = 0, xmin = x[0], xmax = x[0];
    int zc = 0, zc1 = 0, zc2 = 0;
    for (int t = 0; t < 63; t++) {
        double a = fabs(d1[t]);
        if (a > dmax) dmax = a;
        dabs += a;
        if (s[t] * s[t + 1] < 0) { zc++; if (t < 31) zc1++; else if (t >= 32) zc2++; }
        if (fabs(x[t]) > maxabs) maxabs = fabs(x[t]);
        if (x[t] < xmin) xmin = x[t];
        if (x[t] > xmax) xmax = x[t];
    }
    if (fabs(x[63]) > maxabs) maxabs = fabs(x[63]);
    if (x[63] < xmin) xmin = x[63];
    if (x[63] > xmax) xmax = x[63];
    for (int t = 1; t < 63; t++) {
        double v = fabs(x[t + 1] - 2 * x[t] + x[t - 1]);
        if (v > spk) spk = v;
    }
    double slope = 0;
    for (int t = 0; t < 64; t++) slope += s[t] * (t - 31.5);
    slope /= 21840.0;
    f[0] = m0; f[1] = fstd(x, 64);
    f[2] = fmean(x + 32, 32) - fmean(x, 32);
    f[3] = fstd(x + 32, 32) - fstd(x, 32);
    f[4] = spk; f[5] = dmax; f[6] = dabs / 63.0;
    f[7] = (double)(zc2 - zc1); f[8] = (double)zc;
    f[9] = maxabs; f[10] = xmax - xmin;
    f[11] = slope;
    f[12] = FAC(x, 32); f[13] = FAC(x + 32, 32);
    f[14] = fstd(d1 + 32, 31) - fstd(d1, 31);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != 0x31464E41 || nf != NF || nw != 8 + 4L * (3 * nf + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 8), *isd = mu + nf, *w = isd + nf;
    float bf; memcpy(&bf, w + nf, 4);
    double b = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        feats(xi, f);
        double score = b;
        for (int j = 0; j < nf; j++) score += (double)w[j] * (f[j] - (double)mu[j]) * (double)isd[j];
        unsigned char out = score > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```