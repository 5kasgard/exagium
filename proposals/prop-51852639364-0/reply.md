```hypothesis
Family: label-resid (robust-residual feature detector). The anomalies are defined in the time structure of the
window, not in per-byte marginals: a spike is a huge local jump/curvature, a level shift is a step in the mean,
a frequency change is an asymmetry in local energy/roughness. A byte-wise linear model (label-linear) sees each
byte independently and must re-learn sinusoid phase from raw quantized values; instead I compute six handcrafted
time-domain features per window (max |smoothed residual|, max |first diff|, max split-point mean shift of the
residual, energy asymmetry between halves, max |second difference|, residual std), detrended by a 9-tap moving
average so the sinusoid itself cancels. A logistic layer over these features should separate the three anomaly
types from normal windows with far fewer effective parameters. Falsification: if dev accuracy of label-resid is
<= label-linear (or equal with no cost win), the features do not capture the injected anomalies and the family fails.
Cost: O(d) per item, ~7 features, ~100 instructions/item — well below the table family's 64*W lookups.
```

```python
"""label-resid: robust time-domain residual features + logistic head for fixed-length ordinal windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seedless, single thread)
Features per 64-sample window s (decoded (x*8/255)-4): 9-tap moving-average detrend r = s - MA(s,9);
f1=max|r|, f2=max|diff(r)|, f3=max over split points of |mean(r[right])-mean(r[left])| (level shift),
f4=|mean(r^2 right)-mean(r^2 left)| (frequency-change energy asymmetry), f5=max|second diff of s| (spike),
f6=std(r). Standardized by train mu/sd; full-batch Adam logistic regression, fixed hyperparameters.
Weights: int32 magic 0x52455331, d, F, C=2; float32 mu[F], sd[F], w[F], b. Class 1 iff w.z + b > 0."""
import json, struct, sys

import numpy as np

LR, L2, EPOCHS = 0.05, 1e-3, 400


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    s = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = s.shape
    pad = np.pad(s, ((0, 0), (4, 4)), mode="edge")
    c = np.cumsum(pad, axis=1)
    ma = (c[:, 8:] - c[:, :-8]) / 9.0
    r = s - ma
    dr = np.diff(r, axis=1)
    d2 = np.zeros_like(s)
    d2[:, 1:-1] = 2.0 * s[:, 1:-1] - s[:, :-2] - s[:, 2:]
    cs = np.zeros((n, d + 1))
    cs[:, 1:] = np.cumsum(r, axis=1)
    f3 = np.zeros(n)
    for p in (16, 24, 32, 40, 48):
        left = cs[:, p] / p
        right = (cs[:, d] - cs[:, p]) / (d - p)
        f3 = np.maximum(f3, np.abs(right - left))
    e = np.zeros((n, d + 1))
    e[:, 1:] = np.cumsum(r * r, axis=1)
    f4 = np.abs((e[:, d] - e[:, d // 2]) - e[:, d // 2]) / (d // 2)
    F = np.stack([np.abs(r).max(1), np.abs(dr).max(1), f3, f4,
                  np.abs(d2).max(1), r.std(1)], axis=1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-6] = 1.0
    Z = (F - mu) / sd
    n, k = Z.shape
    w = np.zeros(k)
    b = 0.0
    mw = np.zeros(k); vw = np.zeros(k)
    mb = vb = 0.0
    for t in range(1, EPOCHS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = p - y
        gw = (Z.T @ g) / n + L2 * w
        gb = g.sum() / n
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x52455331, d, k, 2)
    out += np.concatenate([mu, sd, w, [b]]).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: robust residual features + linear score. ./infer weights.bin in.rec N
 * Weights: int32 magic 0x52455331, d, F, C(=2); float32 mu[F], sd[F], w[F], b. Output byte: 1 iff score > 0. */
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

#define MAXD 4096
#define MAXF 64

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x52455331) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d < 1 || d > MAXD || F < 1 || F > MAXF || C != 2 ||
        nw != 16 + (long)F * 12 + 4) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + F;
    const float *w  = sd + F;
    float bias = *(const float *)(w + F);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double s[MAXD], r[MAXD], cs[MAXD + 1], ce[MAXD + 1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) s[j] = (double)xi[j] * (8.0 / 255.0) - 4.0;
        /* 9-tap moving average, edge-padded */
        for (int j = 0; j < d; j++) {
            int a = j - 4 < 0 ? 0 : j - 4, b = j + 4 > d - 1 ? d - 1 : j + 4;
            double m = 0; for (int t = a; t <= b; t++) m += s[t];
            r[j] = s[j] - m / (double)(b - a + 1);
        }
        cs[0] = ce[0] = 0.0;
        for (int j = 0; j < d; j++) { cs[j + 1] = cs[j] + r[j]; ce[j + 1] = ce[j] + r[j] * r[j]; }
        double f1 = 0, f2 = 0, f3 = 0, f4, f5 = 0, f6 = 0;
        for (int j = 0; j < d; j++) { double a = fabs(r[j]); if (a > f1) f1 = a; }
        for (int j = 1; j < d; j++) { double a = fabs(r[j] - r[j - 1]); if (a > f2) f2 = a; }
        int splits[5] = {16, 24, 32, 40, 48};
        for (int t = 0; t < 5; t++) {
            int p = splits[t]; if (p >= d) continue;
            double left = cs[p] / p, right = (cs[d] - cs[p]) / (d - p);
            double a = fabs(right - left); if (a > f3) f3 = a;
        }
        f4 = fabs((ce[d] - ce[d / 2]) - ce[d / 2]) / (d / 2);
        for (int j = 1; j + 1 < d; j++) {
            double a = fabs(2.0 * s[j] - s[j - 1] - s[j + 1]); if (a > f5) f5 = a;
        }
        double mr = cs[d] / d;
        for (int j = 0; j < d; j++) f6 += (r[j] - mr) * (r[j] - mr);
        f6 = sqrt(f6 / d);
        double f[6] = {f1, f2, f3, f4, f5, f6};
        if (F > 6) { fprintf(stderr, "bad feature count\n"); return 3; }
        double score = bias;
        for (int j = 0; j < F; j++) {
            double z = (f[j] - (double)mu[j]) / (double)sd[j];
            score += (double)w[j] * z;
        }
        unsigned char out = score > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```