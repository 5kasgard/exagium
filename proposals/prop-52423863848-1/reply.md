```hypothesis
Family: label-anomfeat — handcrafted anomaly-statistics features + logistic head, exported as a single threshold.
The three anomaly types in the card (spike ±8 sd, level shift +6 sd, frequency change) are each directly captured by a
cheap statistic: max z-score / second-difference / max-deviation-from-median for spikes, half-mean and sliding-window
mean contrasts for level shifts, and per-half lag-1 autocorrelation / diff-energy / zero-crossing contrasts for
frequency changes. A logistic head over ~11 standardized features should beat label-linear's 16K-parameter byte
lookup table, which must discover these statistics from raw bytes, and inference costs O(d) adds instead of 64 table
lookups per class. Balanced class weights plus a decision threshold tuned on the card's tuning split (last 20% of
train.in) handles the 10% positive rate; the final model is retrained on all of train with that threshold.
Failure mode: if dev accuracy of the feature model is below label-linear (or equal at higher ns/item), the generators
carry signal these statistics miss, and the family should be dropped.
```

```python
"""label-anomfeat: handcrafted anomaly statistics + logistic head + tuned threshold.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Hyperparameters fixed; the decision threshold is chosen on the card's tuning split (last 20% of train.in, file
order), then the model is retrained on all of train. Weights format: int32 magic 0x41464F31, int32 nF, then
float64 mu[nF], sd[nF], W[nF], bias, threshold."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x41464F31
D = 64
LR, ITERS, L2, SEED = 0.2, 5000, 1e-3, 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def ac1(x):
    mu = x.mean(axis=1, keepdims=True)
    a, b = x[:, :-1] - mu, x[:, 1:] - mu
    return (a * b).sum(1) / (np.sqrt((a * a).sum(1) * (b * b).sum(1)) + 1e-9)


def feats(X):
    X = np.asarray(X, dtype=np.float64)
    y = (X - 127.5) / 127.5
    n = len(y)
    m = y.mean(1)
    s = y.std(1)
    s = np.where(s < 1e-9, 1e-9, s)
    F = np.zeros((n, 11))
    F[:, 0] = m
    F[:, 1] = s
    F[:, 2] = np.abs(y - m[:, None]).max(1) / s
    med = np.median(y, axis=1)
    F[:, 3] = np.abs(y - med[:, None]).max(1) / s
    F[:, 4] = np.abs(y[:, 1:-1] - (y[:, :-2] + y[:, 2:]) / 2.0).max(1) / s
    F[:, 5] = np.abs(y[:, :32].mean(1) - y[:, 32:].mean(1)) / s
    c = np.zeros((n, D + 1))
    c[:, 1:] = np.cumsum(y, axis=1)
    best = np.zeros(n)
    for i in range(49):
        a = (c[:, i + 8] - c[:, i]) / 8.0
        b = (c[:, i + 16] - c[:, i + 8]) / 8.0
        best = np.maximum(best, np.abs(a - b))
    F[:, 6] = best / s
    F[:, 7] = np.abs(ac1(y[:, :32]) - ac1(y[:, 32:]))
    F[:, 8] = np.abs(np.diff(y, axis=1)).mean(1) / s
    d = y - m[:, None]
    F[:, 9] = (d[:, :-1] * d[:, 1:] < 0).mean(1)
    F[:, 10] = np.abs(np.diff(y, axis=1)).max(1) / s
    return F


def fit(F, y):
    mu, sd = F.mean(0), F.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Z = (F - mu) / sd
    n = len(y)
    np_ = max(int((y == 1).sum()), 1)
    sw = np.where(y == 1, (n - np_) / np_, 1.0)
    sw = sw / sw.sum() * n
    w = np.zeros(F.shape[1])
    b = 0.0
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        e = (p - y) * sw
        gw = (e @ Z) / n + L2 * w
        gb = e.mean()
        w -= LR * gw
        b -= LR * gb
    return mu, sd, w, b


def main():
    json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    n = len(y)
    nT = n - n // 5  # tuning split: last 20%, file order

    mu, sd, w, b = fit(F[:nT], y[:nT])
    sc_t = ((F[:nT] - mu) / sd) @ w + b
    sc_v = ((F[nT:] - mu) / sd) @ w + b
    yv = y[nT:]
    cands = np.unique(sc_v)
    mids = [(cands[0] - 1.0)] + [((cands[i] + cands[i + 1]) / 2.0) for i in range(len(cands) - 1)] + [cands[-1] + 1.0]
    best_thr, best_acc = mids[0], -1.0
    for t in mids:
        acc = ((sc_v > t).astype(np.float64) == yv).mean()
        if acc > best_acc + 1e-15:
            best_acc, best_thr = acc, t

    mu, sd, w, b = fit(F, y)  # final retrain on all of train
    out = struct.pack("<2i", MAGIC, F.shape[1])
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes() + w.astype("<f8").tobytes()
    out += struct.pack("<2d", b, best_thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anomfeat: ./infer weights.bin in.rec N
 * Recomputes the 11 anomaly statistics from the 64 raw bytes, standardizes with stored mu/sd, scores with the
 * stored linear head, thresholds. Output: one byte per record, the class (0/1).
 * Weights format: int32 magic 0x41464F31, int32 nF, float64 mu[nF], sd[nF], W[nF], float64 bias, threshold. */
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

#define D 64
#define NF 11

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

static double median(double *v, int n) { /* v modified; n even -> mean of two middle */
    qsort(v, n, sizeof(double), cmpd);
    return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

static double features(const unsigned char *b, double *F, double *y) {
    double m = 0, s = 0;
    for (int t = 0; t < D; t++) y[t] = ((double)b[t] - 127.5) / 127.5;
    for (int t = 0; t < D; t++) m += y[t];
    m /= D;
    for (int t = 0; t < D; t++) { double d = y[t] - m; s += d * d; }
    s = sqrt(s / D);
    if (s < 1e-9) s = 1e-9;
    double yv[D]; for (int t = 0; t < D; t++) yv[t] = y[t];
    double med = median(yv, D);
    double f2 = 0, f3 = 0;
    for (int t = 0; t < D; t++) {
        double a = fabs(y[t] - m) / s; if (a > f2) f2 = a;
        double c = fabs(y[t] - med) / s; if (c > f3) f3 = c;
    }
    double f4 = 0;
    for (int t = 1; t < D - 1; t++) {
        double a = fabs(y[t] - (y[t - 1] + y[t + 1]) / 2.0) / s; if (a > f4) f4 = a;
    }
    double m1 = 0, m2 = 0;
    for (int t = 0; t < 32; t++) m1 += y[t];
    for (int t = 32; t < D; t++) m2 += y[t];
    m1 /= 32.0; m2 /= 32.0;
    double f5 = fabs(m1 - m2) / s;
    double c[D + 1]; c[0] = 0;
    for (int t = 0; t < D; t++) c[t + 1] = c[t] + y[t];
    double f6 = 0;
    for (int i = 0; i < 49; i++) {
        double a = (c[i + 8] - c[i]) / 8.0, b = (c[i + 16] - c[i + 8]) / 8.0;
        double d = fabs(a - b) / s; if (d > f6) f6 = d;
    }
    double halves[2] = {0, 0};
    for (int h = 0; h < 2; h++) {
        const double *x = y + h * 32;
        double mm = 0; for (int t = 0; t < 32; t++) mm += x[t];
        mm /= 32.0;
        double ab = 0, aa = 0, bb = 0;
        for (int t = 0; t < 31; t++) {
            double u = x[t] - mm, v = x[t + 1] - mm;
            ab += u * v; aa += u * u; bb += v * v;
        }
        halves[h] = ab / (sqrt(aa * bb) + 1e-9);
    }
    double f7 = fabs(halves[0] - halves[1]);
    double f8 = 0, f10 = 0;
    for (int t = 0; t < D - 1; t++) {
        double a = fabs(y[t + 1] - y[t]);
        f8 += a;
        if (a / s > f10) f10 = a / s;
    }
    f8 = f8 / (D - 1) / s;
    double f9 = 0;
    for (int t = 0; t < D - 1; t++)
        if ((y[t] - m) * (y[t + 1] - m) < 0) f9 += 1.0;
    f9 /= (D - 1);
    F[0] = m; F[1] = s; F[2] = f2; F[3] = f3; F[4] = f4; F[5] = f5;
    F[6] = f6; F[7] = f7; F[8] = f8; F[9] = f9; F[10] = f10;
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 24 || wb[0] != 0x31 || wb[1] != 0x4f || wb[2] != 0x46 || wb[3] != 0x41) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nF;
    memcpy(&nF, wb + 4, 4);
    if (nF != NF || nw != 24 + 24L * nF) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 8), *sd = mu + nF, *W = sd + nF;
    double bias, thr;
    memcpy(&bias, (const unsigned char *)(W + nF), 8);
    memcpy(&thr, (const unsigned char *)(W + nF) + 8, 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double F[NF], y[D];
        features(xi, F, y);
        double sc = bias;
        for (int j = 0; j < NF; j++) sc += W[j] * ((F[j] - mu[j]) / sd[j]);
        out1 = sc > thr ? 1 : 0;
        put_rec(stdout, &out1, 1);
    }
    return 0;
}
```