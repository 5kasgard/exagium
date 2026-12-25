```hypothesis
Family: label-resid-feat — handcrafted residual / change-point features + balanced logistic regression.
Why: the anomalies are defined by local structure (spike, level shift, frequency change), not by
absolute pixel-like values, so a linear model on raw quantized bytes (label-linear) must learn
shape filters from scratch. Moving-average residuals, first-difference statistics, best-split
mean shift, split difference-energy, deviation from the median, and zero-crossing count map the
three injected anomaly types almost directly onto a few monotone features; a weighted logistic
on ~10 standardized features should separate 90/10 classes better than 65536-dim raw-byte
encoding, at ~10x lower infer cost per item (no 64x256 table lookups).
Falsification: if dev accuracy of this family is <= label-linear's on this card (or the
change-point features are uninformative and it degrades to majority+epsilon), the hypothesis
fails and the family should be dropped for this task.
Determinism: no RNG (zero init, full-batch GD), so reproduce gives byte-identical weights.
```

```python
"""label-resid-feat: handcrafted residual/change-point features + balanced logistic regression
for fixed-size byte label tasks. python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic: seed-free, zero init, full-batch gradient descent, stdlib+numpy only.
weights.bin: int32 magic 0x31504552 ('REP1'), int32 F (n features), int32 d (bytes per item),
then float32 mu[F], sd[F], w[F], b. infer computes the same features in C and thresholds
logit > 0 (class 1 = anomaly)."""
import json, struct, sys

import numpy as np

MAGIC = 0x31504552
ITERS, LR, L2 = 4000, 0.5, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Y):
    n, d = Y.shape
    F = np.zeros((n, 10))
    pre = np.concatenate([np.zeros((n, 1)), np.cumsum(Y, axis=1)], axis=1)
    r = np.empty_like(Y)
    for i in range(d):
        lo, hi = max(0, i - 4), min(d, i + 5)
        r[:, i] = Y[:, i] - (pre[:, hi] - pre[:, lo]) / (hi - lo)
    F[:, 0] = np.abs(r).max(axis=1)          # max residual from 9-wide moving average
    F[:, 1] = r.std(axis=1)                  # residual spread
    F[:, 2] = np.abs(r).mean(axis=1)
    D = np.diff(Y, axis=1)                   # first differences, m = d-1
    m = d - 1
    F[:, 3] = np.abs(D).max(axis=1)          # spike detector
    F[:, 4] = D.std(axis=1)
    F[:, 5] = np.abs(D).mean(axis=1)
    ps = np.concatenate([np.zeros((n, 1)), np.cumsum(D * D, axis=1)], axis=1)
    s = np.zeros(n)
    for t in range(16, d - 16):              # best split in difference energy: freq change
        e1 = ps[:, t] / t
        e2 = (ps[:, m] - ps[:, t]) / (m - t)
        s = np.maximum(s, np.abs(e1 - e2))
    F[:, 7] = s
    sh = np.zeros(n)
    for t in range(8, d - 8):                # best split in level: level shift
        ml = pre[:, t] / t
        mr = (pre[:, d] - pre[:, t]) / (d - t)
        sh = np.maximum(sh, np.abs(ml - mr))
    F[:, 6] = sh
    Ys = np.sort(Y, axis=1)
    med = 0.5 * (Ys[:, d // 2 - 1] + Ys[:, d // 2])
    F[:, 8] = np.abs(Y - med[:, None]).max(axis=1)   # robust outlier size
    mu = Y.mean(axis=1, keepdims=True)
    F[:, 9] = ((Y[:, 1:] - mu) * (Y[:, :-1] - mu) < 0).sum(axis=1)  # zero crossings
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Y = X.astype(np.float64) * (8.0 / 255.0) - 4.0   # undo the card's quantization
    F = features(Y)
    n = F.shape[0]
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    pos = y == 1
    sw = np.where(pos, n / (2.0 * max(pos.sum(), 1)), n / (2.0 * max(n - pos.sum(), 1)))
    w = np.zeros(Z.shape[1])
    b = 0.0
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = (p - 1.0) * sw
        gw = (Z.T @ g) / n + L2 * w
        gb = g.sum() / n
        w -= LR * gw
        b -= LR * gb
    out = struct.pack("<3i", MAGIC, Z.shape[1], d)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid-feat: ./infer weights.bin in.rec N
 * Recomputes the train.py residual/change-point features per 64-byte window, z-scores them,
 * applies the stored logistic weights, outputs class 1 if logit > 0 else 0.
 * Weights format: int32 magic 0x31504552, int32 F, int32 d, float32 mu[F], sd[F], w[F], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x31504552

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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

static void features(const double *y, int d, double *F) {
    int m = d - 1;
    double *pre = malloc(sizeof(double) * (d + 1));
    double *ps = malloc(sizeof(double) * (m + 1));
    double *r = malloc(sizeof(double) * d);
    double *D = malloc(sizeof(double) * m);
    double *ys = malloc(sizeof(double) * d);
    if (!pre || !ps || !r || !D || !ys) { fprintf(stderr, "oom\n"); exit(3); }
    pre[0] = 0.0;
    for (int i = 0; i < d; i++) pre[i + 1] = pre[i] + y[i];
    double maxr = 0.0, sumr = 0.0, sumr2 = 0.0;
    for (int i = 0; i < d; i++) {
        int lo = i - 4 < 0 ? 0 : i - 4, hi = i + 5 > d ? d : i + 5;
        r[i] = y[i] - (pre[hi] - pre[lo]) / (hi - lo);
        double a = fabs(r[i]);
        if (a > maxr) maxr = a;
        sumr += a; sumr2 += r[i] * r[i];
    }
    double mr = sumr / d;
    F[0] = maxr;
    F[1] = sqrt(sumr2 / d - mr * mr);
    F[2] = mr;
    double maxd = 0.0, sumd = 0.0, sumd2 = 0.0;
    for (int i = 0; i < m; i++) {
        D[i] = y[i + 1] - y[i];
        double a = fabs(D[i]);
        if (a > maxd) maxd = a;
        sumd += a; sumd2 += D[i] * D[i];
    }
    double md = sumd / m;
    F[3] = maxd;
    F[4] = sqrt(sumd2 / m - md * md);
    F[5] = md;
    ps[0] = 0.0;
    for (int i = 0; i < m; i++) ps[i + 1] = ps[i] + D[i] * D[i];
    double s = 0.0;
    for (int t = 16; t < d - 16; t++) {
        double e1 = ps[t] / t, e2 = (ps[m] - ps[t]) / (m - t);
        double a = fabs(e1 - e2);
        if (a > s) s = a;
    }
    F[7] = s;
    double sh = 0.0;
    for (int t = 8; t < d - 8; t++) {
        double ml = pre[t] / t, mrr = (pre[d] - pre[t]) / (d - t);
        double a = fabs(ml - mrr);
        if (a > sh) sh = a;
    }
    F[6] = sh;
    memcpy(ys, y, sizeof(double) * d);
    qsort(ys, d, sizeof(double), cmpd);
    double med = 0.5 * (ys[d / 2 - 1] + ys[d / 2]);
    double my = 0.0;
    for (int i = 0; i < d; i++) my += y[i];
    my /= d;
    double mo = 0.0;
    for (int i = 0; i < d; i++) {
        double a = fabs(y[i] - med);
        if (a > mo) mo = a;
    }
    F[8] = mo;
    long zc = 0;
    for (int i = 0; i + 1 < d; i++)
        if ((y[i] - my) * (y[i + 1] - my) < 0.0) zc++;
    F[9] = (double)zc;
    free(pre); free(ps); free(r); free(D); free(ys);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24) { }
    int32_t magic; int F, d;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&d, wb + 8, 4);
    if (magic != MAGIC || F < 1 || F > 1024 || d < 8 || d > 65536 ||
        nw != 12L + 4L * (3L * F + 1)) { fprintf(stderr, "bad weights\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *sd = mu + F, *w = sd + F;
    float bf; memcpy(&bf, wb + 12 + 4L * 3 * F, 4);
    double b = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *y = malloc(sizeof(double) * d), *fv = malloc(sizeof(double) * F);
    unsigned char out = 0;
    if (!y || !fv) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) y[j] = xi[j] * (8.0 / 255.0) - 4.0;
        features(y, d, fv);
        double logit = b;
        for (int j = 0; j < F; j++) logit += (double)w[j] * ((fv[j] - (double)mu[j]) / (double)sd[j]);
        out = logit > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```