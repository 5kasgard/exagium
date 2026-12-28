```hypothesis
Family: label-statlin — a hand-crafted "window statistics + logistic" family, distinct from table/MLP/knn/gbdt/ngram families. Each 64-byte window is mapped to 12 physical features (mean, std, range, mean/max first difference, second-difference stats, median-5 residual max, lag-1 autocorrelation, best split-point mean shift, high-frequency energy ratio, max linear-trend residual) that directly expose the three injected anomaly types (spike -> median residual / second difference; level shift -> split mean; frequency change -> autocorrelation / diff-energy ratio). A L2 logistic model is fit by weighted Newton iterations, deterministic in numpy; the positive-class weight is picked on the card's tuning split (last 20% of train.in) then retrained on all data. This should beat raw-byte linear tables because the discriminative statistics are nonlinear functions of the bytes that a per-byte lookup table can only approximate additively. Failure mode: if dev accuracy of statlin is <= label-linear, the injected anomalies are not captured by these statistics and the family should be dropped.
```
```python
"""label-statlin: fixed-size byte windows -> hand-crafted time-series statistics -> L2 logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib+numpy, single thread)
Features (double precision, computed identically in infer.c):
  0 mean, 1 std, 2 max|d1|, 3 mean|d1|, 4 max|x - med5|, 5 lag1 autocorr, 6 max split mean shift (8..56),
  7 std of d2, 8 max|d2|, 9 range, 10 std(d1)/std(x), 11 max |x - linear fit|.
Weights file: int32 magic 0x4C545346, nF; float32 mu[nF], sd[nF], w[nF], bias."""
import json, math, struct, sys

import numpy as np

MAGIC, NF = 0x4C545346, 12
LAM, NEWTON, SEED = 1.0, 20, 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def med5(w):
    a = sorted(w)
    return a[2]


def feats_row(x):
    n = len(x)
    xd = np.asarray(x, dtype=np.float64)
    m = xd.mean()
    sd = xd.std()
    d1 = np.diff(xd)
    d2 = xd[2:] - 2.0 * xd[1:-1] + xd[:-2]
    med = np.array([med5(xd[max(0, i - 2):min(n, i + 3)]) for i in range(n)])
    f4 = np.abs(xd - med).max()
    c = xd - m
    den = (c * c).sum()
    f5 = (c[:-1] * c[1:]).sum() / den if den > 0 else 0.0
    best = 0.0
    cs = np.cumsum(xd)
    tot = cs[-1]
    for s in range(8, n - 8):
        left = cs[s - 1] / s
        right = (tot - cs[s - 1]) / (n - s)
        best = max(best, abs(left - right))
    # linear fit residual
    t = np.arange(n, dtype=np.float64)
    tm, xm = t.mean(), xd.mean()
    b = ((t - tm) * (xd - xm)).sum() / ((t - tm) ** 2).sum()
    f11 = np.abs(xd - (xm + b * (t - tm))).max()
    s1 = d1.std() if len(d1) > 1 else 0.0
    return np.array([m, sd, np.abs(d1).max(), np.abs(d1).mean(), f4, f5, best,
                     d2.std(), np.abs(d2).max(), xd.max() - xd.min(),
                     s1 / (sd + 1e-9), f11])


def fit(X1, y, sw, lam):
    w = np.zeros(X1.shape[1])
    for _ in range(NEWTON):
        p = 1.0 / (1.0 + np.exp(-(X1 @ w)))
        g = X1.T @ (sw * (p - y))
        g[-1] = 0.0  # don't penalize bias
        r = sw * p * (1 - p)
        H = X1.T @ (X1 * r[:, None])
        H[np.diag_indices_from(H)] += lam
        H[-1, -1] += 1e-9
        w -= np.linalg.solve(H, g)
    return w


def main():
    json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = len(recs)
    F = np.array([feats_row(r) for r in recs])
    # tuning split: last 20% of train.in, file order
    ntr = n - n // 5
    Fs, ys, Fv, yv = F[:ntr], y[:ntr], F[ntr:], y[ntr:]
    best = (-1.0, 1.0, None, None)
    for wp in (1.0, 2.0, 3.0, 5.0, 8.0):
        mu, sd = Fs.mean(0), Fs.std(0)
        sd[sd < 1e-9] = 1.0
        Zs = (Fs - mu) / sd
        Zv = (Fv - mu) / sd
        sw = np.where(ys > 0, wp, 1.0)
        w = fit(np.hstack([Zs, np.ones((len(Zs), 1))]), ys, sw, LAM)
        pred = ((Zv @ w[:-1] + w[-1]) > 0).astype(np.float64)
        acc = (pred == yv).mean()
        if acc > best[0]:
            best = (acc, wp, mu.copy(), sd.copy())
    # final fit on all training data with chosen weight
    wp = best[1]
    mu, sd = F.mean(0), F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    sw = np.where(y > 0, wp, 1.0)
    w = fit(np.hstack([Z, np.ones((n, 1))]), y, sw, LAM)
    out = struct.pack("<2i", MAGIC, NF)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w[:-1].astype("<f4").tobytes() + np.array([w[-1]], dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-statlin: ./infer weights.bin in.rec N — computes 12 time-series statistics per 64-byte window
 * (identical definitions to train.py), standardizes, applies a logistic weight vector, and writes one
 * output byte per record: 1 if score > 0, else 0. Format: int32 magic, int32 nF, f32 mu[nF], sd[nF], w[nF], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 12
#define MAGIC 0x4C545346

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void features(const unsigned char *x, int n, double *f) {
    double m = 0;
    for (int i = 0; i < n; i++) m += x[i];
    m /= n;
    double v = 0;
    for (int i = 0; i < n; i++) { double d = x[i] - m; v += d * d; }
    double sd = sqrt(v / n);
    double maxa1 = 0, suma1 = 0, maxd2 = 0, sq2 = 0;
    for (int i = 1; i < n; i++) {
        double d = fabs((double)x[i] - x[i - 1]);
        if (d > maxa1) maxa1 = d;
        suma1 += d;
    }
    for (int i = 2; i < n; i++) {
        double d = fabs((double)x[i] - 2.0 * x[i - 1] + x[i - 2]);
        if (d > maxd2) maxd2 = d;
        sq2 += (x[i] - 2.0 * x[i - 1] + x[i - 2]) * (x[i] - 2.0 * x[i - 1] + x[i - 2]);
    }
    double sd2 = sqrt(sq2 / (n - 2));
    double f4 = 0;
    for (int i = 0; i < n; i++) {
        double w[5]; int c = 0;
        for (int j = i - 2; j <= i + 2; j++)
            if (j >= 0 && j < n) w[c++] = x[j];
        qsort(w, c, sizeof(double), cmpd);
        double r = fabs((double)x[i] - w[c / 2]);
        if (r > f4) f4 = r;
    }
    double c0 = 0, den = 0;
    for (int i = 0; i < n; i++) { double d = x[i] - m; c0 += i < n - 1 ? d * (x[i + 1] - m) : 0; den += d * d; }
    double f5 = den > 0 ? c0 / den : 0.0;
    double *cs = malloc(sizeof(double) * n);
    double acc = 0, tot = 0;
    for (int i = 0; i < n; i++) { acc += x[i]; cs[i] = acc; }
    tot = acc;
    double best = 0;
    for (int s = 8; s < n - 8; s++) {
        double left = cs[s - 1] / s, right = (tot - cs[s - 1]) / (n - s);
        double sh = fabs(left - right);
        if (sh > best) best = sh;
    }
    double tm = (n - 1) / 2.0, xm = m, num = 0, dt = 0;
    for (int i = 0; i < n; i++) { num += ((double)i - tm) * (x[i] - xm); dt += ((double)i - tm) * ((double)i - tm); }
    double b = num / dt;
    double f11 = 0, mx = 0, mn = 255;
    double s1 = 0;
    for (int i = 1; i < n; i++) s1 += ((double)x[i] - x[i - 1]) * (x[i] - x[i - 1]);
    s1 = sqrt(s1 / (n - 1));
    for (int i = 0; i < n; i++) {
        double r = fabs(x[i] - (xm + b * (i - tm)));
        if (r > f11) f11 = r;
        if (x[i] > mx) mx = x[i];
        if (x[i] < mn) mn = x[i];
    }
    f[0] = m; f[1] = sd; f[2] = maxa1; f[3] = suma1 / (n - 1); f[4] = f4; f[5] = f5;
    f[6] = best; f[7] = sd2; f[8] = maxd2; f[9] = mx - mn; f[10] = s1 / (sd + 1e-9); f[11] = f11;
    free(cs);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t magic, nf;
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != MAGIC || nf != NF || nw != 8 + 16L * NF) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + NF, *w = sd + NF, *bp = w + NF;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * NF);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < 17) { fprintf(stderr, "item %ld too short\n", i); return 3; }
        features(xi, (int)k, f);
        double s = *bp;
        for (int j = 0; j < NF; j++) s += w[j] * ((f[j] - mu[j]) / sd[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        fputc(out, stdout);
    }
    return 0;
}
```