```hypothesis
Family: label-resid — a handcrafted residual-feature detector with a small deterministic logistic head.
Each 64-sample window is dequantized to float, a quadratic trend is removed by least squares, and 12
physically-motivated features are extracted (max/mean residual, residual std, half-window mean shift,
second-largest residual, threshold exceedance counts, zero crossings, lag-1 autocorrelation, max/mean
first difference, residual range). These directly separate the three injected anomaly types: spikes give
one huge residual with a small second max, level shifts give a large half-window mean shift, and
frequency changes give many zero crossings, low lag-1 autocorrelation and a large second max. A plain
sinusoid plus noise leaves small, near-independent residuals on all of them. The feature extractor is
fixed (no tuning), the logistic head trains full-batch with fixed iterations, so training is
deterministic, seconds-fast, and inference is ~12 multiply-adds per item after an O(64) pass — far
cheaper than the table-linear dot product over 64*256 floats. Failure mode: if dev accuracy does not
beat label-linear (~0.90 majority floor + marginal gains), the residual features are not separating the
injection types, and the family should be dropped.
```

```python
"""label-resid: quadratic-trend residual features + deterministic logistic head for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib+numpy, single thread)
Weights: int32 magic 0x52534631, F; float32 mean[F], invstd[F], w[F], b."""
import json, struct, sys

import numpy as np

D, F = 64, 12
ITERS, LR, L2 = 4000, 0.5, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def quad_fit(y):
    """Least-squares quadratic fit via Cramer's rule (same arithmetic as infer.c)."""
    n = y.shape[0]
    j = np.arange(D, dtype=np.float64)
    p0, p1, p2, p3, p4 = np.ones(D), j, j * j, j * j * j, j * j * j * j
    S0, S1, S2, S3, S4 = float(p0.sum()), float(p1.sum()), float(p2.sum()), float(p3.sum()), float(p4.sum())
    Sy0 = y @ p0
    Sy1 = y @ p1
    Sy2 = y @ p2
    det = S0 * (S2 * S4 - S3 * S3) - S1 * (S1 * S4 - S2 * S3) + S2 * (S1 * S3 - S2 * S2)
    cr0 = Sy0 * (S2 * S4 - S3 * S3) - S1 * (Sy1 * S4 - S3 * Sy2) + S2 * (Sy1 * S3 - S2 * Sy2)
    cr1 = S0 * (Sy1 * S4 - S3 * Sy2) - Sy0 * (S1 * S4 - S2 * S3) + S2 * (S1 * Sy2 - Sy1 * S2)
    cr2 = S0 * (S2 * Sy2 - Sy1 * S3) - S1 * (S1 * Sy2 - Sy1 * S2) + Sy0 * (S1 * S3 - S2 * S2)
    a, b, c = cr0 / det, cr1 / det, cr2 / det
    return y - (a[:, None] + b[:, None] * j[None, :] + c[:, None] * j[None, :] * j[None, :])


def features(Xb):
    y = Xb.astype(np.float64) / 255.0 * 8.0 - 4.0
    r = quad_fit(y)
    ar = np.abs(r)
    dr = np.diff(r, axis=1)
    dy = np.diff(y, axis=1)
    srt = np.sort(ar, axis=1)
    f = np.empty((y.shape[0], F), dtype=np.float64)
    f[:, 0] = ar.max(axis=1)
    f[:, 1] = ar.mean(axis=1)
    f[:, 2] = r.std(axis=1)
    f[:, 3] = np.abs(r[:, 32:].mean(axis=1) - r[:, :32].mean(axis=1))
    f[:, 4] = srt[:, -2]
    f[:, 5] = (ar > 2.5).sum(axis=1)
    f[:, 6] = ((r[:, 1:] * r[:, :-1]) < 0).sum(axis=1)
    f[:, 7] = (r[:, 1:] * r[:, :-1]).sum(axis=1) / ((r * r).sum(axis=1) + 1e-9)
    f[:, 8] = np.abs(dy).max(axis=1)
    f[:, 9] = np.abs(dr).mean(axis=1)
    f[:, 10] = r.max(axis=1) - r.min(axis=1)
    f[:, 11] = (ar > 1.5).sum(axis=1)
    return f


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    Fm = features(X)
    mu = Fm.mean(axis=0)
    sd = Fm.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Fm - mu) / sd
    n = Z.shape[0]
    w = np.zeros(F, dtype=np.float64)
    b = 0.0
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        gw = Z.T @ (p - y) / n + L2 * w
        gb = float((p - y).mean())
        w -= LR * gw
        b -= LR * gb
    out = struct.pack("<2i", 0x52534631, F)
    out += mu.astype("<f4").tobytes() + (1.0 / sd).astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N — quadratic-residual features + logistic head.
 * Weights: int32 magic 0x52534631, F; float32 mean[F], invstd[F], w[F], b. Output: one byte class per record. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64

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

static double r_[D], dyv[D - 1], drv[D - 1], ar[D];

static void features(const unsigned char *xb, double *f, int F) {
    double y[D];
    for (int i = 0; i < D; i++) y[i] = (double)xb[i] / 255.0 * 8.0 - 4.0;
    double S1 = 0, S2 = 0, S3 = 0, S4 = 0, Sy0 = 0, Sy1 = 0, Sy2 = 0;
    for (int i = 0; i < D; i++) {
        double ji = (double)i, yi = y[i], j2 = ji * ji;
        S1 += ji; S2 += j2; S3 += j2 * ji; S4 += j2 * j2;
        Sy0 += yi; Sy1 += yi * ji; Sy2 += yi * j2;
    }
    double S0 = 64.0;
    double det = S0 * (S2 * S4 - S3 * S3) - S1 * (S1 * S4 - S2 * S3) + S2 * (S1 * S3 - S2 * S2);
    double cr0 = Sy0 * (S2 * S4 - S3 * S3) - S1 * (Sy1 * S4 - S3 * Sy2) + S2 * (Sy1 * S3 - S2 * Sy2);
    double cr1 = S0 * (Sy1 * S4 - S3 * Sy2) - Sy0 * (S1 * S4 - S2 * S3) + S2 * (S1 * Sy2 - Sy1 * S2);
    double cr2 = S0 * (S2 * Sy2 - Sy1 * S3) - S1 * (S1 * Sy2 - Sy1 * S2) + Sy0 * (S1 * S3 - S2 * S2);
    double a = cr0 / det, b = cr1 / det, c = cr2 / det;
    double mxa = 0, mra = 0, msum = 0, m2sum = 0, half_a = 0, half_b = 0;
    double sr = 0, srr = 0, zc = 0, mxdy = 0, mdr = 0, rmin = 1e30, rmax = -1e30, gt15 = 0, gt25 = 0;
    for (int i = 0; i < D; i++) {
        double ri = y[i] - (a + b * (double)i + c * (double)i * (double)i);
        r_[i] = ri; ar[i] = ri < 0 ? -ri : ri;
        if (i) { double d = y[i] - y[i - 1], ad = d < 0 ? -d : d; if (ad > mxdy) mxdy = ad; }
        if (ar[i] > mxa) mxa = ar[i];
        mra += ar[i]; sr += ri; srr += ri * ri;
        if (i < 32) half_a += ri; else half_b += ri;
        if (ri < rmin) rmin = ri;
        if (ri > rmax) rmax = ri;
        if (ar[i] > 1.5) gt15 += 1;
        if (ar[i] > 2.5) gt25 += 1;
    }
    for (int i = 1; i < D; i++) {
        double p = r_[i] * r_[i - 1], dp = r_[i] - r_[i - 1], adp = dp < 0 ? -dp : dp;
        srp_add(&zc, p);
        mdr += adp;
        drv[i - 1] = p; /* placeholder, autocorr uses accumulated product */
    }
    /* recompute cleanly: products and zero crossings */
    double prod = 0;
    for (int i = 1; i < D; i++) {
        prod += r_[i] * r_[i - 1];
        if (r_[i] * r_[i - 1] < 0) zc += 1;
    }
    double meanr = sr / D, var = srr / D - meanr * meanr;
    if (var < 0) var = 0;
    f[0] = mxa;
    f[1] = mra / D;
    double sd = var > 0 ? var : 0; sd = sd > 0 ? sd : 0;
    /* std via sqrt */
    f[2] = sqrt_(sd);
    f[3] = (half_b - half_a) / 32.0; if (f[3] < 0) f[3] = -f[3];
    /* second-largest |r| */
    double m1 = -1, m2 = -1;
    for (int i = 0; i < D; i++) { if (ar[i] > m1) { m2 = m1; m1 = ar[i]; } else if (ar[i] > m2) m2 = ar[i]; }
    f[4] = m2;
    f[5] = gt25;
    f[6] = zc;
    f[7] = prod / (srr + 1e-9);
    f[8] = mxdy;
    f[9] = mdr / (D - 1);
    f[10] = rmax - rmin;
    f[11] = gt15;
    (void)mra; (void)m2sum; (void)msum; (void)drv; (void)dyv;
}
```