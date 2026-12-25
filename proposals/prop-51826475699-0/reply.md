```hypothesis
Family: label-featanom — feature-based logistic regression with hand-crafted time-series features
computed from the raw 64 bytes (mean, std, mean |first difference|, least-squares slope, max/std
of the residual from the linear fit, second-half minus first-half mean, lag-1 autocorrelation of
each half and their difference, max |second difference|), standardized on train, then a single
deterministic full-batch Adam-trained logistic unit. The three anomaly types are exactly what
these features isolate: a spike dominates max residual / max second difference, a level shift
dominates the half-means difference, a frequency change dominates the autocorrelation difference.
So a tiny linear model on ~9 informative features should match or beat the 16k-parameter byte
table of label-linear, while infer cost per item is a few hundred float ops instead of 64 table
lookups over W hidden units. Failure mode: if residual/autocorr features under-detect injected
events (noisy scale-2 sinusoids), dev accuracy will fall below the label-linear number or below
the majority floor; that result would show the family does not work here.
```

```python
"""label-featanom: hand-crafted time-series features + logistic regression for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: full-batch Adam, fixed iters)
Weights: int32 magic 0x41464531 ("AEF1"), int32 nf, then float32 mu[nf], isd[nf], w[nf], b."""
import json, struct, sys

import numpy as np

ITERS, LR = 400, 0.08


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = X.astype(np.float64)
    n = X.shape[1]
    i = np.arange(n, dtype=np.float64)
    ic = i - i.mean()
    denom = (ic * ic).sum()
    mean = X.mean(1)
    slope = ((X - mean[:, None]) * ic).sum(1) / denom
    r = X - (mean[:, None] + slope[:, None] * i)
    half = n // 2
    m1 = X[:, :half].mean(1)
    m2 = X[:, half:].mean(1)

    def ac(Y):
        d = Y - Y.mean(1, keepdims=True)
        den = (d * d).sum(1)
        den = np.where(den == 0, 1.0, den)
        return (d[:, :-1] * d[:, 1:]).sum(1) / den

    d1 = np.diff(X, axis=1)
    d2 = np.diff(d1, axis=1)
    F = np.stack([mean, X.std(1), np.abs(d1).mean(1), slope,
                  np.abs(r).max(1), r.std(1), m2 - m1,
                  ac(X[:, :half]) - ac(X[:, half:]),
                  np.abs(d2).max(1)], axis=1)
    return F


def main():
    json.load(open(sys.argv[1]))  # card read for contract completeness
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    Z = (F - mu) / sd
    nf = Z.shape[1]
    w = np.zeros(nf)
    b = 0.0
    m = np.zeros(nf)
    v = np.zeros(nf)
    mb = vb = 0.0
    n = len(y)
    for t in range(1, ITERS + 1):
        z = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-z))
        g = p - y
        gw = (Z.T @ g) / n
        gb = g.mean()
        m = 0.9 * m + 0.1 * gw
        v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<2i", 0x41464531, nf)
    out += mu.astype("<f4").tobytes() + (1.0 / sd).astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featanom infer: ./infer weights.bin in.rec N
 * Recomputes the 9 features per 64-byte window in double, standardizes with stored mu/isds,
 * applies a single logistic weight vector; output byte is 1 if z > 0 else 0. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 9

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

static double lag1ac(const double *x, int n) {
    double m = 0.0;
    for (int i = 0; i < n; i++) m += x[i];
    m /= n;
    double num = 0.0, den = 0.0;
    for (int i = 0; i < n; i++) { double d = x[i] - m; den += d * d; }
    for (int i = 0; i + 1 < n; i++) num += (x[i] - m) * (x[i + 1] - m);
    return den == 0.0 ? 0.0 : num / den;
}

static void features(const unsigned char *xb, double *F) {
    int n = 64, half = n / 2;
    double mean = 0.0;
    for (int i = 0; i < n; i++) mean += xb[i];
    mean /= n;
    double var = 0.0;
    for (int i = 0; i < n; i++) { double d = xb[i] - mean; var += d * d; }
    double sd = sqrt(var / n);
    /* least-squares slope */
    double icmean = (n - 1) / 2.0, num = 0.0, den = 0.0;
    for (int i = 0; i < n; i++) { double ic = i - icmean; den += ic * ic; num += ic * (xb[i] - mean); }
    double slope = num / den;
    double maxr = 0.0, rmean = 0.0;
    double r[64];
    for (int i = 0; i < n; i++) {
        r[i] = xb[i] - (mean + slope * (i - icmean));
        rmean += r[i];
    }
    rmean /= n;
    double rvar = 0.0;
    for (int i = 0; i < n; i++) {
        r[i] -= rmean;
        rvar += r[i] * r[i];
        double a = fabs(r[i] + rmean);
        if (a > maxr) maxr = a;
    }
    double rsd = sqrt(rvar / n);
    double m1 = 0.0, m2 = 0.0;
    for (int i = 0; i < half; i++) m1 += xb[i];
    for (int i = half; i < n; i++) m2 += xb[i];
    m1 /= half; m2 /= n - half;
    double d1sum = 0.0, maxd2 = 0.0;
    double x[64];
    for (int i = 0; i < n; i++) x[i] = xb[i];
    for (int i = 0; i + 1 < n; i++) d1sum += fabs(x[i + 1] - x[i]);
    for (int i = 0; i + 2 < n; i++) {
        double d2 = fabs(x[i + 2] - 2.0 * x[i + 1] + x[i]);
        if (d2 > maxd2) maxd2 = d2;
    }
    double ac1 = lag1ac(x, half), ac2 = lag1ac(x + half, n - half);
    F[0] = mean; F[1] = sd; F[2] = d1sum / (n - 1); F[3] = slope;
    F[4] = maxr; F[5] = rsd; F[6] = m2 - m1; F[7] = ac1 - ac2; F[8] = maxd2;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4);
    memcpy(&nf, wb + 4, 4);
    if (magic != 0x41464531 || nf != NF || nw != 8 + 4L * (3 * nf + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 8);
    const float *isd = mu + nf;
    const float *w = isd + nf;
    float bf;
    memcpy(&bf, w + nf, 4);
    double b = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out = 0;
    double F[NF];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        const unsigned char *xi = x + pos + 4;
        pos += 4 + k;
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, F);
        double z = b;
        for (int j = 0; j < NF; j++) z += w[j] * ((F[j] - mu[j]) * isd[j]);
        out = z > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```