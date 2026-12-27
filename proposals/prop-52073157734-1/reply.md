```hypothesis
Family: specstat — a hand-crafted statistical feature set (linear-detrend residuals: max |r|/sd, kurtosis, 8-block mean jumps for level shifts; per-16-block roughness ratio and half-wave roughness difference for frequency changes; 4-sample block means/stds) fed to a plain L2 logistic regression. All features are scale-free ratios or raw summaries computable in ~64* few ops, so infer cost stays near the linear floor (~2-3k ins/item) while the features directly encode the three injected anomaly types (spike, level shift, frequency change) that raw-byte linear models must discover on their own. Failure signal: if dev accuracy does not beat label-linear (~0.96) or the anomaly-feature baselines (~0.975 at similar cost), the feature set is missing the discriminative statistic and the family should be dropped.
```
```python
"""specstat: statistical anomaly features + L2 logistic regression for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (on raw byte values): mean, std, detrended-residual sd, max|residual|/sd, residual kurtosis,
max 8-block mean jump /sd, mean |dy|, sd of second difference, roughness halves diff and normalized diff,
roughness of four 16-sample blocks + range ratio, 16 block means of 4, 16 block stds of 4,
plus squares of the four key ratio features. 51 features total, standardized; weights folded to raw scale.
Weights file: int32 magic 0x31525053, d, nfeat; float32 w[nfeat], b."""
import json, struct, sys

import numpy as np

SEED = 1
ITERS, LR, L2 = 4000, 0.05, 1e-3
MAGIC = 0x31525053


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(y):
    n = y.shape[0]
    t = np.arange(64.0)
    tm = 31.5
    mean = y.mean(1)
    yc = y - mean[:, None]
    st = ((t - tm) ** 2).mean()
    slope = (yc * (t - tm)).sum(1) / 64.0 / st
    r = yc - slope[:, None] * (t - tm)
    s = np.maximum(np.sqrt((r * r).mean(1)), 1e-6)
    maxabs = np.abs(r).max(1)
    r4 = (r ** 4).mean(1)
    std_y = y.std(1)
    m8 = y.reshape(n, 8, 8).mean(2)
    maxdif8 = np.abs(np.diff(m8, axis=1)).max(1)
    dy = np.diff(y, axis=1)
    ady = np.abs(dy)
    rough = ady.mean(1)
    d2 = np.diff(y, 2, axis=1)
    sdd = np.sqrt((d2 * d2).mean(1))
    rough1 = ady[:, :31].mean(1)
    rough2 = ady[:, 32:].mean(1)
    rk = ady.reshape(n, 4, 15).mean(2)
    ratio = (rk.max(1) - rk.min(1)) / (rk.mean(1) + 1e-9)
    m4 = y.reshape(n, 16, 4).mean(2)
    s4 = y.reshape(n, 16, 4).std(2)
    F = np.column_stack([
        mean, std_y, s, maxabs / s, r4 / s ** 4, maxdif8 / s,
        rough, sdd, rough1 - rough2,
        np.abs(rough1 - rough2) / (rough1 + rough2 + 1e-9),
        rk, ratio, m4, s4,
    ])
    F = np.column_stack([F, F[:, 3] ** 2, F[:, 5] ** 2, F[:, 9] ** 2, F[:, 14] ** 2])
    return F


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    ylab = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X.astype(np.float64))
    n, nf = F.shape
    mu = F.mean(0)
    sd = np.maximum(F.std(0), 1e-8)
    Z = (F - mu) / sd
    yy = ylab[:, None]
    rng = np.random.default_rng(SEED)
    w = np.zeros((nf, 1))
    b = 0.0
    mw = np.zeros_like(w); vw = np.zeros_like(w)
    mb = 0.0; vb = 0.0
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        gw = Z.T @ (p - yy) / n + L2 * w
        gb = (p - yy).mean()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    weff = (w.ravel() / sd)
    beff = float(b) - float((w.ravel() * mu / sd).sum())
    out = struct.pack("<3i", MAGIC, 64, nf)
    out += np.concatenate([weff, [beff]]).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* specstat: ./infer weights.bin in.rec N — statistical features + logistic threshold.
 * Weights: int32 magic 0x31525053, d (=64), nfeat; float32 w[nfeat], b. Output byte = score > 0. */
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

static double features(const unsigned char *xi, double *F) {
    double y[64], r[64], m8[8], rk[4], m4[16], s4[16];
    for (int j = 0; j < 64; j++) y[j] = (double)xi[j];
    double mean = 0; for (int j = 0; j < 64; j++) mean += y[j]; mean /= 64.0;
    double var_y = 0; for (int j = 0; j < 64; j++) { double d = y[j] - mean; var_y += d * d; } var_y /= 64.0;
    double cov = 0; for (int j = 0; j < 64; j++) cov += (y[j] - mean) * (j - 31.5); cov /= 64.0;
    double slope = cov / 853.3333333333334; /* mean((t-31.5)^2) over t=0..63 */
    double s2 = 0, maxabs = 0, r4 = 0;
    for (int j = 0; j < 64; j++) {
        r[j] = (y[j] - mean) - slope * (j - 31.5);
        s2 += r[j] * r[j];
        r4 += r[j] * r[j] * r[j] * r[j];
        if (fabs(r[j]) > maxabs) maxabs = fabs(r[j]);
    }
    s2 /= 64.0; r4 /= 64.0;
    double s = sqrt(s2); if (s < 1e-6) s = 1e-6;
    for (int k = 0; k < 8; k++) { double m = 0; for (int j = 0; j < 8; j++) m += y[k * 8 + j]; m8[k] = m / 8.0; }
    double maxdif8 = 0;
    for (int k = 0; k < 7; k++) { double df = fabs(m8[k + 1] - m8[k]); if (df > maxdif8) maxdif8 = df; }
    double rough = 0;
    for (int j = 0; j < 63; j++) rough += fabs(y[j + 1] - y[j]);
    rough /= 63.0;
    double sdd2 = 0;
    for (int j = 0; j < 62; j++) { double dv = y[j + 2] - 2.0 * y[j + 1] + y[j]; sdd2 += dv * dv; }
    sdd2 /= 62.0; double sdd = sqrt(sdd2);
    double r1 = 0, r2 = 0;
    for (int j = 0; j < 31; j++) r1 += fabs(y[j + 1] - y[j]);
    r1 /= 31.0;
    for (int j = 32; j < 63; j++) r2 += fabs(y[j + 1] - y[j]);
    r2 /= 31.0;
    double rkmin = 1e30, rkmax = -1e30, rksum = 0;
    for (int k = 0; k < 4; k++) {
        double sm = 0;
        for (int j = 0; j < 15; j++) sm += fabs(y[k * 16 + j + 1] - y[k * 16 + j]);
        rk[k] = sm / 15.0;
        if (rk[k] < rkmin) rkmin = rk[k];
        if (rk[k] > rkmax) rkmax = rk[k];
        rksum += rk[k];
    }
    double ratio = (rkmax - rkmin) / (rksum / 4.0 + 1e-9);
    for (int k = 0; k < 16; k++) {
        double m = 0, v = 0;
        for (int j = 0; j < 4; j++) m += y[k * 4 + j];
        m /= 4.0;
        for (int j = 0; j < 4; j++) { double d = y[k * 4 + j] - m; v += d * d; }
        m4[k] = m; s4[k] = sqrt(v / 4.0);
    }
    int i = 0;
    F[i++] = mean;
    F[i++] = sqrt(var_y);
    F[i++] = s;
    F[i++] = maxabs / s;
    F[i++] = r4 / (s * s * s * s);
    F[i++] = maxdif8 / s;
    F[i++] = rough;
    F[i++] = sdd;
    F[i++] = r1 - r2;
    F[i++] = fabs(r1 - r2) / (r1 + r2 + 1e-9);
    for (int k = 0; k < 4; k++) F[i++] = rk[k];
    F[i++] = ratio;
    for (int k = 0; k < 16; k++) F[i++] = m4[k];
    for (int k = 0; k < 16; k++) F[i++] = s4[k];
    F[i++] = F[3] * F[3];
    F[i++] = F[5] * F[5];
    F[i++] = F[9] * F[9];
    F[i++] = F[14] * F[14];
    return (double)i;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x31525053) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nfeat = hd[2];
    if (d != 64 || nfeat < 1 || nfeat > 1024 || nw != 12 + 4L * (nfeat + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 3);
    float b0 = W[nfeat];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[64];
    unsigned char out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, F);
        double sc = (double)b0;
        for (int j = 0; j < nfeat; j++) sc += (double)W[j] * F[j];
        out = sc > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```