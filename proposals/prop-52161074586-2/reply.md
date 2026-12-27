```hypothesis
Family: label-resid-logreg — a "robust-residual feature" linear model, designed for this anomaly generator.
Idea: all three anomaly types (spike, level shift, frequency change) are pointwise departures from a locally
smooth sinusoid. Decode bytes to volts, subtract a moving-median baseline (window 5), and build 10 scalar
features: max/counts of standardized residuals (spikes), residual RMS, CUSUM max and half-mean gap (level
shifts), and per-frequency-bin DFT magnitude spread across four 16-sample blocks (frequency changes). Train a
class-weighted logistic regression on these 10 features in numpy; infer.c recomputes the same features in C.
Why: hand-crafted features aligned with the generator should separate the 10% anomalous windows far better
than a generic per-byte linear table, which must learn time structure from scratch; inference is also ~50x
cheaper than the table model (10 features vs 64x256 lookups).
Falsifier: if tuning-split accuracy of the residual features does not exceed the label-linear dev baseline
(meaning the features miss the generator's anomaly modes), the family fails and should be dropped.
```

```python
"""label-resid-logreg: robust moving-median residual features + class-weighted logistic regression
for fixed-size byte label tasks. python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (fixed seeds, no RNG use). Weights: 'RSLG', nfeat=10, float32 mu[10], sd[10], w[10], b."""
import json, math, struct, sys

import numpy as np

NF = 10
L2 = 1e-4
LR = 0.05
ITERS = 3000
WPOS_GRID = (1.0, 2.0, 3.0, 5.0)


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = (X.astype(np.float64) / 255.0) * 8.0 - 4.0
    n, d = v.shape
    pad = np.pad(v, ((0, 0), (2, 2)), mode="edge")
    win = np.stack([pad[:, i:i + d] for i in range(5)], axis=2)
    med = np.median(win, axis=2)
    r = v - med
    mad = np.median(np.abs(r), axis=1) * 1.4826
    sd = np.where(mad > 1e-6, mad, 1.0)
    rn = r / sd[:, None]
    f = np.empty((n, NF))
    f[:, 0] = np.abs(rn).max(1)
    f[:, 1] = (np.abs(rn) > 3.0).sum(1)
    f[:, 2] = (np.abs(rn) > 4.0).sum(1)
    f[:, 3] = np.sqrt((rn * rn).mean(1))
    c = np.cumsum(v - v.mean(1, keepdims=True), axis=1)
    f[:, 4] = np.abs(c).max(1) / (sd * math.sqrt(d))
    f[:, 5] = np.abs(v[:, : d // 2].mean(1) - v[:, d // 2:].mean(1)) / sd
    b = v.reshape(n, 4, 16)
    t = np.arange(16.0)
    M = np.empty((n, 4, 4))
    for k in range(1, 5):
        ang = 2.0 * math.pi * k * t / 16.0
        re = (b * np.cos(ang)).sum(3)
        im = (b * np.sin(ang)).sum(3)
        M[:, :, k - 1] = np.hypot(re, im) / 16.0
    f[:, 6:10] = (M.max(1) - M.min(1)) / (M.mean(1) + 1e-6)
    return f


def fit(Z, y, wpos):
    n = len(y)
    sw = np.where(y == 1, wpos, 1.0)
    w = np.zeros(NF)
    b = 0.0
    m = np.zeros(NF); v = np.zeros(NF); mb = 0.0; vb = 0.0
    swsum = sw.sum()
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = (p - y) * sw
        gw = Z.T @ g / swsum + L2 * w
        gb = g.sum() / swsum
        m = 0.9 * m + 0.1 * gw
        v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        c = 1.0 - 0.9 ** t
        cb = 1.0 - 0.999 ** t
        w -= LR * (m / c) / (np.sqrt(v / cb) + 1e-8)
        b -= LR * (mb / c) / (np.sqrt(vb / cb) + 1e-8)
    return w, b


def main():
    json.load(open(sys.argv[1]))
    recs_x = records(sys.argv[2])
    recs_y = records(sys.argv[3])
    X = np.frombuffer(b"".join(recs_x), dtype=np.uint8).reshape(-1, len(recs_x[0]))
    y = np.array([r[0] for r in recs_y], dtype=np.int64)

    # choose positive-class weight on the tuning split only (last 20% of train.in, file order)
    n = len(y)
    ntr = n - n // 5
    Ft, Fv = feats(X[:ntr]), feats(X[ntr:])
    yt, yv = y[:ntr], y[ntr:]
    mu, s = Ft.mean(0), Ft.std(0)
    s = np.where(s > 1e-9, s, 1.0)
    Zv = (Fv - mu) / s
    best, best_acc = WPOS_GRID[0], -1.0
    for wp in WPOS_GRID:
        w, b = fit((Ft - mu) / s, yt, wp)
        pred = ((Zv @ w + b) >= 0.0).astype(np.int64)
        acc = (pred == yv).mean()
        if acc > best_acc:
            best, best_acc = wp, acc

    F = feats(X)
    mu, s = F.mean(0), F.std(0)
    s = np.where(s > 1e-9, s, 1.0)
    w, b = fit((F - mu) / s, y, best)
    out = (struct.pack("<4siiii", b"RSLG", NF, 0, 0, 0)
           + mu.astype("<f4").tobytes() + s.astype("<f4").tobytes()
           + w.astype("<f4").tobytes() + struct.pack("<f", b))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid-logreg: ./infer weights.bin in.rec N
 * Recomputes the moving-median residual features of train.py in C, applies the stored
 * standardization and logistic weights, and emits one byte per record (1 = anomaly).
 * Weights: 'RSLG', nfeat (must be 10), then float32 mu[10], sd[10], w[10], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 10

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median(double *a, int n) {
    qsort(a, n, sizeof(double), cmpd);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static void features(const unsigned char *xb, int d, const float *mu, const float *sd,
                     const float *w, float b, int *cls) {
    double v[64], pad[68], med[5], r[64], ar[64], c[64], f[NF];
    int i, j, k;
    for (j = 0; j < d; j++) v[j] = ((double)xb[j] / 255.0) * 8.0 - 4.0;
    pad[0] = pad[1] = v[0];
    pad[d] = pad[d + 1] = v[d - 1];
    for (j = 0; j < d; j++) pad[j + 2] = v[j];
    for (j = 0; j < d; j++) {
        for (i = 0; i < 5; i++) med[i] = pad[j + i];
        qsort(med, 5, sizeof(double), cmpd);
        r[j] = v[j] - med[2];
        ar[j] = fabs(r[j]);
    }
    double mad = median(ar, d) * 1.4826;
    double s = mad > 1e-6 ? mad : 1.0;
    double mx = 0.0, c1 = 0.0, c2 = 0.0, ms = 0.0;
    for (j = 0; j < d; j++) {
        double rn = r[j] / s, a = fabs(rn);
        if (a > mx) mx = a;
        if (a > 3.0) c1 += 1.0;
        if (a > 4.0) c2 += 1.0;
        ms += rn * rn;
    }
    f[0] = mx; f[1] = c1; f[2] = c2; f[3] = sqrt(ms / d);
    double vm = 0.0;
    for (j = 0; j < d; j++) vm += v[j];
    vm /= d;
    double cm = 0.0, cmx = 0.0;
    for (j = 0; j < d; j++) { cm += v[j] - vm; if (fabs(cm) > cmx) cmx = fabs(cm); }
    f[4] = cmx / (s * sqrt((double)d));
    double m1 = 0.0, m2 = 0.0;
    for (j = 0; j < d / 2; j++) { m1 += v[j]; m2 += v[d / 2 + j]; }
    f[5] = fabs(m1 - m2) / (d / 2) / s;
    double Mmax[4] = {0, 0, 0, 0}, Mmin[4], Msum[4] = {0, 0, 0, 0};
    for (k = 0; k < 4; k++) Mmin[k] = 1e300;
    for (k = 1; k <= 4; k++) {
        for (int blk = 0; blk < 4; blk++) {
            double re = 0.0, im = 0.0;
            for (i = 0; i < 16; i++) {
                double ang = 2.0 * M_PI * (double)k * (double)i / 16.0;
                re += v[blk * 16 + i] * cos(ang);
                im += v[blk * 16 + i] * sin(ang);
            }
            double mag = hypot(re, im) / 16.0;
            int ki = k - 1;
            if (mag > Mmax[ki]) Mmax[ki] = mag;
            if (mag < Mmin[ki]) Mmin[ki] = mag;
            Msum[ki] += mag;
        }
    }
    for (k = 0; k < 4; k++) f[6 + k] = (Mmax[k] - Mmin[k]) / (Msum[k] / 4.0 + 1e-6);
    double z = b;
    for (i = 0; i < NF; i++)
        z += w[i] * (((float)f[i] - mu[i]) / (sd[i] > 0.0f ? sd[i] : 1.0f));
    double p = 1.0 / (1.0 + exp(-z));
    *cls = (p >= 0.5) ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "RSLG", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    if (nf != NF || nw != 16 + 4L * NF * 4) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + NF;
    const float *w = sd + NF;
    float b;
    memcpy(&b, w + NF, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes\n", i, k); return 3; }
        int cls;
        features(xi, (int)k, mu, sd, w, b, &cls);
        unsigned char out = (unsigned char)cls;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```