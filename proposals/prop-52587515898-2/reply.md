```hypothesis
Family: label-anofeat — handcrafted time-series anomaly features (max |second difference|, top-k second differences, half-window mean shift, first-difference magnitude and its half-window shift, range) fed to a small logistic model trained in numpy and exported as float64 feature weights; infer.c recomputes the features per 64-byte window in O(d).
Why: the card says anomalies are exactly spike (+-8 sd), level shift (+6 sd), or frequency change — all are linearly (or near-linearly) separable in these statistics, unlike raw bytes where label-linear must learn them from scratch per byte position. A handful of global features should generalize better from 4000 examples than 64*256 lookup weights, and inference is ~100x cheaper per item.
What would show it does not: if dev accuracy is at or below the label-linear score (or the majority floor ~0.895), the feature set is missing the anomaly modes and the family fails.
```
```python
"""label-anofeat: handcrafted anomaly features + logistic regression for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per window (byte values treated as signal): f1=max|2nd diff|, f2=|mean(2nd half)-mean(1st half)|,
f3=mean|1st diff|, f3b=|mean|1st diff| 2nd half - 1st half|, f4=max-min, f5=mean of top-3 |2nd diff|, f6=f1^2/100.
Standardized by train mean/sd; logistic via full-batch Adam (fixed steps).
Weights: magic b'AF01', int32 nf, float64 mean[nf], sd[nf], w[nf], bias. Decision: p(class1) > 0.5."""
import json, struct, sys

import numpy as np

SEED, STEPS, LR = 1, 4000, 0.05


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    b = X.astype(np.float64)
    d2 = b[:, 2:] - 2.0 * b[:, 1:-1] + b[:, :-2]
    a2 = np.abs(d2)
    f1 = a2.max(axis=1)
    a2s = np.sort(a2, axis=1)
    f5 = a2s[:, -3:].mean(axis=1)
    f2 = np.abs(b[:, b.shape[1] // 2:].mean(axis=1) - b[:, :b.shape[1] // 2].mean(axis=1))
    ad = np.abs(np.diff(b, axis=1))
    f3 = ad.mean(axis=1)
    h = b.shape[1] // 2
    f3b = np.abs(ad[:, h:].mean(axis=1) - ad[:, :h].mean(axis=1))
    f4 = b.max(axis=1) - b.min(axis=1)
    f6 = f1 * f1 * 0.01
    return np.stack([f1, f2, f3, f3b, f4, f5, f6], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    Z = np.concatenate([Z, np.ones((Z.shape[0], 1))], axis=1)  # bias column
    w = np.zeros(Z.shape[1])
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    n = Z.shape[0]
    pos = max(y.sum(), 1.0)
    neg = max(n - y.sum(), 1.0)
    sw = np.where(y > 0, n / (2.0 * pos), n / (2.0 * neg))  # balanced class weights
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w)))
        g = Z.T @ ((p - y) * sw) / n
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    nf = F.shape[1]
    out = b"AF01" + struct.pack("<i", nf)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += w[:nf].astype("<f8").tobytes() + np.array([w[nf]], "<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the anomaly features per 64-byte window and applies the trained logistic model.
 * Weights: magic 'AF01', int32 nf, float64 mean[nf], sd[nf], w[nf], bias (all little-endian). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXF 64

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
    return x < y ? -1 : x > y ? 1 : 0;
}

static void features(const unsigned char *x, int d, double *f) {
    double a2[MAXF], ad[MAXF];
    int n2 = d - 2, nd = d - 1, h = d / 2;
    double maxa2 = 0, mn = 255, mx = 0, s1 = 0, s2 = 0, ad1 = 0, ad2 = 0;
    for (int i = 0; i < n2; i++) {
        double v = (double)x[i + 2] - 2.0 * x[i + 1] + x[i];
        a2[i] = fabs(v);
        if (a2[i] > maxa2) maxa2 = a2[i];
    }
    for (int i = 0; i < nd; i++) {
        ad[i] = fabs((double)x[i + 1] - x[i]);
        if (i < h) ad1 += ad[i]; else ad2 += ad[i];
    }
    for (int i = 0; i < d; i++) {
        double v = x[i];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        if (i < h) s1 += v; else s2 += v;
    }
    qsort(a2, n2, sizeof(double), cmpd);
    double top3 = 0;
    for (int i = 0; i < 3 && i < n2; i++) top3 += a2[n2 - 1 - i];
    if (n2 < 3) top3 = n2 ? top3 / n2 : 0; else top3 /= 3.0;
    f[0] = maxa2;
    f[1] = fabs(s2 / (d - h) - s1 / h);
    f[2] = 0; for (int i = 0; i < nd; i++) f[2] += ad[i]; f[2] /= nd;
    f[3] = fabs(ad2 / (nd - h) - ad1 / h);
    f[4] = mx - mn;
    f[5] = top3;
    f[6] = f[0] * f[0] * 0.01;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 + 4 || memcmp(wb, "AF01", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    if (nf < 1 || nf > MAXF || nw != 8 + 4 + (long)nf * 8 * 3 + 8) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 8);
    const double *sd = mu + nf;
    const double *w = sd + nf;
    double bias;
    memcpy(&bias, w + nf, 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[MAXF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        features(xi, (int)k, f);
        double z = bias;
        for (int j = 0; j < nf; j++) z += w[j] * ((f[j] - mu[j]) / sd[j]);
        unsigned char out = z > 0.0 ? 1 : 0;
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```