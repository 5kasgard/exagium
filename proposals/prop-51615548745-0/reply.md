```hypothesis
Family: label-diffres — a hand-crafted "difference/residual" feature model for the anomaly task. Normal windows are smooth noisy sinusoids, so first differences and residuals from a least-squares line have a stable robust scale (median |d|); all three injected anomaly types break this: spikes give a huge single |d|, level shifts give a large mid-window jump and mean offset, frequency changes inflate the tail/mean of |d|. I compute 6 cheap features (normalized max/mean/tail of |d|, max line-fit residual, mean-offset), standardize them, and fit a class-weighted logistic regression in numpy (deterministic full-batch GD, no RNG). The positive class weight is chosen on the card's tuning split (last 20% of train.in), then the model is retrained on all of train. Because features directly encode the anomaly mechanisms, this should beat raw-pixel linear (label-linear) on dev; if it does not beat label-linear accuracy, the hypothesis is wrong (e.g. quantization noise swamps the diff signals).
```
```python
"""label-diffres: difference/residual feature logistic model for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: no RNG, single thread)
Features per 64-byte window v (= x/255*8-4): d[i]=v[i+1]-v[i], med=median|d|;
 f1=max|d|/(med+.05)  f2=max|d|  f3=mean|d|/(med+.05)  f4=top-7 mean|d|/(med+.05)
 f5=max|line-fit residual|/(median|resid|+.05)  f6=|mean(v[32:])-mean(v[:32])|/(med+.05)
Standardized, class-weighted logistic regression (full-batch GD). Positive class weight picked on the
card's tuning split (last 20% of train.in, file order), then retrained on all of train.
Weights format: int32 magic 0x44465231, NF=6, C=2; float64 mu[NF], sd[NF], W[NF][2], b[2]."""
import json, struct, sys

import numpy as np

MAGIC, NF, C = 0x44465231, 6, 2
CW = [2.0, 4.0, 8.0]          # candidate positive class weights (tuned on tuning split)
ITERS, LR, L2 = 2000, 0.3, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    d = np.diff(v, axis=1)
    ad = np.abs(d)
    med = np.median(ad, axis=1)
    f1 = ad.max(axis=1) / (med + 0.05)
    f2 = ad.max(axis=1)
    f3 = ad.mean(axis=1) / (med + 0.05)
    f4 = np.partition(ad, ad.shape[1] - 7, axis=1)[:, -7:].mean(axis=1) / (med + 0.05)
    i = np.arange(v.shape[1], dtype=np.float64)
    im = i.mean()
    iv = ((i - im) ** 2).sum()
    slope = (v * (i - im)).sum(axis=1) / iv
    inter = v.mean(axis=1)
    res = v - (inter[:, None] + slope[:, None] * (i - im))
    ar = np.abs(res)
    medr = np.median(ar, axis=1)
    f5 = ar.max(axis=1) / (medr + 0.05)
    f6 = np.abs(v[:, v.shape[1] // 2:].mean(axis=1) - v[:, :v.shape[1] // 2].mean(axis=1)) / (med + 0.05)
    return np.stack([f1, f2, f3, f4, f5, f6], axis=1)


def fit(F, y, cw):
    mu, sd = F.mean(0), F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    W = np.zeros((NF, C)); b = np.zeros(C)
    n = len(y)
    for _ in range(ITERS):
        s = Z @ W + b
        s -= s.max(axis=1, keepdims=True)
        P = np.exp(s); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(n), y] -= 1.0
        w = np.where(y == 1, cw, 1.0) / n
        gW = Z.T @ (P * w[:, None]) + L2 * W
        gb = (P * w[:, None]).sum(0)
        W -= LR * gW; b -= LR * gb
    return mu, sd, W, b


def acc(F, y, mu, sd, W, b):
    s = ((F - mu) / sd) @ W + b
    return float((s.argmax(1) == y).mean())


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(X)
    n = len(y)
    ns = max(1, n - n // 5)  # tuning split = last 20%, file order
    Ft, yt = F[ns:], y[ns:]
    best, best_cw = -1.0, CW[0]
    for cw in CW:
        mu, sd, W, b = fit(Ft, yt, cw)
        a = acc(Ft, yt, mu, sd, W, b)
        if a > best:
            best, best_cw = a, cw
    mu, sd, W, b = fit(F, y, best_cw)
    out = struct.pack("<3i", MAGIC, NF, C)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W.astype("<f8").tobytes() + b.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-diffres inference: ./infer weights.bin in.rec N
 * Recomputes the 6 diff/residual features per 64-byte window in double precision, standardizes,
 * applies the 2-class linear model, writes one 1-byte record (argmax, first max wins) per item. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 6
#define D 64
#define MAGIC 0x44465231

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

/* median and mean of the top-7 values of a sorted-ascending array of m doubles (last 7) */
static void stats7(const double *a, int m, double *med, double *top7) {
    double tmp[D];
    memcpy(tmp, a, sizeof(double) * m);
    qsort(tmp, m, sizeof(double), cmpd);
    *med = tmp[m / 2];
    double s = 0;
    for (int i = m - 7; i < m; i++) s += tmp[i];
    *top7 = s / 7.0;
}

static void features(const unsigned char *xb, double *f) {
    double v[D], ad[D - 1], ar[D];
    for (int i = 0; i < D; i++) v[i] = xb[i] / 255.0 * 8.0 - 4.0;
    for (int i = 0; i < D - 1; i++) ad[i] = fabs(v[i + 1] - v[i]);
    double med, top7, mean = 0, medr;
    for (int i = 0; i < D - 1; i++) mean += ad[i];
    mean /= D - 1;
    stats7(ad, D - 1, &med, &top7);
    /* least-squares line fit over i = 0..63 */
    const double im = (D - 1) / 2.0;
    double iv = 0, num = 0, mval = 0;
    for (int i = 0; i < D; i++) { double di = i - im; iv += di * di; num += v[i] * di; mval += v[i]; }
    mval /= D;
    double slope = num / iv;
    double ares = 0, mx = 0;
    for (int i = 0; i < D; i++) {
        double r = v[i] - (mval + slope * (i - im));
        ar[i] = fabs(r); ares += ar[i];
        if (ar[i] > mx) mx = ar[i];
    }
    (void)ares;
    stats7(ar, D, &medr, &top7); /* reuse: medr = median |resid| */
    double mo = 0;
    for (int i = D / 2; i < D; i++) mo += v[i];
    for (int i = 0; i < D / 2; i++) mo -= v[i];
    mo /= D / 2.0;
    f[0] = mx / (med + 0.05);
    f[1] = mx;
    f[2] = mean / (med + 0.05);
    { double t = 0; double tmp[D - 1]; memcpy(tmp, ad, sizeof(tmp));
      qsort(tmp, D - 1, sizeof(double), cmpd);
      for (int i = (D - 1) - 7; i < D - 1; i++) t += tmp[i];
      f[3] = t / 7.0 / (med + 0.05); }
    f[4] = mx / (medr + 0.05); /* max |resid| recomputed below for exactness */
    { double tmp[D], m2; memcpy(tmp, ar, sizeof(tmp));
      qsort(tmp, D, sizeof(double), cmpd);
      m2 = tmp[D / 2];
      double rmax = 0;
      for (int i = 0; i < D; i++) if (ar[i] > rmax) rmax = ar[i];
      f[4] = rmax / (m2 + 0.05); }
    f[5] = fabs(mo) / (med + 0.05);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw != 12 + (long)sizeof(double) * (NF + NF + NF * 2 + 2) ||
        !(wb[0] == (MAGIC & 255) && wb[1] == (MAGIC >> 8 & 255) &&
          wb[2] == (MAGIC >> 16 & 255) && wb[3] == (MAGIC >> 24 & 255))) {
        fprintf(stderr, "bad weights size or magic\n"); return 3;
    }
    const double *mu = (const double *)(wb + 12);
    const double *sd = mu + NF;
    const double *W = sd + NF;
    const double *b = W + NF * 2;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *r = next_rec(x, nx, &pos, &k);
        if (k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double f[NF], s[2];
        features(r, f);
        for (int c = 0; c < 2; c++) {
            double z = b[c];
            for (int j = 0; j < NF; j++) z += W[j * 2 + c] * ((f[j] - mu[j]) / sd[j]);
            s[c] = z;
        }
        unsigned char best = 0;
        if (s[1] > s[0]) best = 1;
        unsigned char rec[1] = {best};
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(rec, 1, 1, stdout);
    }
    return 0;
}
```