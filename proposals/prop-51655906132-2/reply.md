```hypothesis
Family: label-robres — a robust-residual feature logistic model. Instead of learning from raw bytes, each 64-sample window is compressed to 7 anomaly-shaped statistics computed with robust filters: top-2 |residuals| after a width-5 moving median (catches ±8sd spikes), residual RMS over signal std (catches frequency changes, which break the median smooth), max |first-difference| z-score (spike edges), half-mean gap (catches +6sd level shifts), fraction of |residual z|>3, and max |second-difference| z-score. A small L2 logistic regression is trained on these 7 standardized features. The generative anomalies are all pointwise/spectral outliers that these statistics expose, so 7 numbers should separate the classes far better per parameter than a 64x256 lookup table, and inference is O(d log d) doubles — cheaper per item than the table family's 64x256 table walk. Failure signature: if dev accuracy of the 7-feature logistic does not beat label-linear (or the features saturate near the majority floor), the residuals are not capturing the injected anomaly types and the family should be dropped.
```

```python
"""Robust-residual feature logistic for 64-byte anomaly windows (family label-robres).
Each window is reduced to 7 robust statistics (moving-median residuals, diff z-scores,
half-mean gap), standardized, and classified by L2 logistic regression trained with
deterministic full-batch Adam. Weights format: magic "ARS1", int32 d, int32 nfeat,
then float64 LE mean[nf], sd[nf], w[nf], bias.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1)
"""
import json, math, struct, sys

import numpy as np

SEED = 1
NF = 7
ITERS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(V):
    """V: (n, 64) float64 decoded windows -> (n, 7) features."""
    pad = np.pad(V, ((0, 0), (2, 2)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, 5, axis=1)
    sm = np.median(win, axis=2)
    r = V - sm
    med = np.median(r, axis=1, keepdims=True)
    mad = np.maximum(1.4826 * np.median(np.abs(r - med), axis=1, keepdims=True), 1e-3)
    rz = np.abs((r - med) / mad)
    top = np.sort(rz, axis=1)[:, ::-1]
    f1, f2 = top[:, 0], top[:, 1]
    sx = np.maximum(V.std(axis=1), 1e-3)
    f3 = np.sqrt(np.mean((r - med) ** 2, axis=1)) / sx
    dv = np.diff(V, axis=1)
    md = np.median(dv, axis=1, keepdims=True)
    madd = np.maximum(1.4826 * np.median(np.abs(dv - md), axis=1, keepdims=True), 1e-3)
    f4 = np.max(np.abs(dv - md) / madd, axis=1)
    f5 = np.abs(V[:, :32].mean(axis=1) - V[:, 32:].mean(axis=1)) / sx
    f6 = np.mean(rz > 3.0, axis=1)
    d2 = np.diff(dv, axis=1)
    md2 = np.median(d2, axis=1, keepdims=True)
    mad2 = np.maximum(1.4826 * np.median(np.abs(d2 - md2), axis=1, keepdims=True), 1e-3)
    f7 = np.max(np.abs(d2 - md2) / mad2, axis=1)
    return np.stack([f1, f2, f3, f4, f5, f6, f7], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    np.random.default_rng(SEED)  # fixed seed; everything below is deterministic
    V = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    F = features(V)
    mu, sd = F.mean(axis=0), np.maximum(F.std(axis=0), 1e-6)
    Z = (F - mu) / sd
    n = Z.shape[0]
    A = np.concatenate([Z, np.ones((n, 1))], axis=1)
    w = np.zeros(NF + 1)
    m = np.zeros(NF + 1)
    v = np.zeros(NF + 1)
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-np.clip(A @ w, -500, 500)))
        g = A.T @ (p - y) / n
        g[:NF] += L2 * w[:NF]
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    W, b = w[:NF], w[NF]
    out = struct.pack("<4sii", b"ARS1", d, NF)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W.astype("<f8").tobytes() + struct.pack("<d", float(b))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Robust-residual feature logistic (label-robres): ./infer weights.bin in.rec N
 * Reads weights ("ARS1", d, nf, float64 mean[nf], sd[nf], w[nf], bias), computes the
 * same 7 features per 64-sample window as train.py, and writes one byte (class 0/1)
 * per input record. Validates the weights file size; never reads past buffers. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 64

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

static double median_sort(double *a, int n) {
    for (int i = 1; i < n; i++) {
        double k = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > k) { a[j + 1] = a[j]; j--; }
        a[j + 1] = k;
    }
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double robust_zmax(const double *x, int n, double *zout) {
    /* z-scores of x around its median with MAD scale; returns max |z| */
    double tmp[MAXD], med, mad = 0.0;
    for (int i = 0; i < n; i++) tmp[i] = x[i];
    med = median_sort(tmp, n);
    for (int i = 0; i < n; i++) tmp[i] = x[i] > med ? x[i] - med : med - x[i];
    mad = median_sort(tmp, n) * 1.4826;
    if (mad < 1e-3) mad = 1e-3;
    double mx = 0.0;
    for (int i = 0; i < n; i++) {
        double z = (x[i] - med) / mad; if (z < 0) z = -z;
        zout[i] = z;
        if (z > mx) mx = z;
    }
    return mx;
}

static void features(const unsigned char *xb, int d, double *f) {
    double v[MAXD], sm[MAXD], r[MAXD], z[MAXD], tmp[MAXD], w5[5];
    for (int i = 0; i < d; i++) v[i] = xb[i] / 255.0 * 8.0 - 4.0;
    for (int i = 0; i < d; i++) {
        for (int j = -2; j <= 2; j++) {
            int ii = i + j; if (ii < 0) ii = 0; if (ii > d - 1) ii = d - 1;
            w5[j + 2] = v[ii];
        }
        for (int a = 1; a < 5; a++) { double k = w5[a]; int b = a - 1;
            while (b >= 0 && w5[b] > k) { w5[b + 1] = w5[b]; b--; } w5[b + 1] = k; }
        sm[i] = w5[2];
    }
    for (int i = 0; i < d; i++) r[i] = v[i] - sm[i];
    double maxrz = robust_zmax(r, d, z);
    /* top two |rz| */
    double f1 = 0.0, f2 = 0.0;
    for (int i = 0; i < d; i++) {
        if (z[i] > f1) { f2 = f1; f1 = z[i]; }
        else if (z[i] > f2) f2 = z[i];
    }
    (void)maxrz;
    /* signal std */
    double mean = 0.0, var = 0.0;
    for (int i = 0; i < d; i++) mean += v[i];
    mean /= d;
    for (int i = 0; i < d; i++) var += (v[i] - mean) * (v[i] - mean);
    var /= d;
    double sx = var > 1e-6 ? var : 1e-6; sx = sx > 0 ? sx : 1e-6;
    double t = sx < 1e-3 ? 1e-3 : sx; /* floor like python */
    /* f3: rms of (r - median(r)) / sx */
    for (int i = 0; i < d; i++) tmp[i] = r[i];
    double rmed = median_sort(tmp, d);
    double ss = 0.0;
    for (int i = 0; i < d; i++) ss += (r[i] - rmed) * (r[i] - rmed);
    double f3 = ss > 0.0 ? ss : 0.0; f3 = f3 / d; f3 = f3 > 0 ? f3 : 0;
    f3 = f3 / t; if (f3 < 0) f3 = -f3;
    /* f4: max |first-diff| z */
    double dv[MAXD];
    for (int i = 0; i < d - 1; i++) dv[i] = v[i + 1] - v[i];
    double f4 = robust_zmax(dv, d - 1, z);
    /* f5: half-mean gap / sx */
    double m1 = 0.0, m2 = 0.0;
    for (int i = 0; i < d / 2; i++) { m1 += v[i]; m2 += v[i + d / 2]; }
    m1 /= (d / 2); m2 /= (d / 2);
    double f5 = (m1 - m2) / t; if (f5 < 0) f5 = -f5;
    /* f6: fraction of |rz| > 3 */
    double cnt = 0.0;
    for (int i = 0; i < d; i++) if (z[i] > 3.0) cnt += 1.0;
    double f6 = cnt / d;
    /* f7: max |second-diff| z */
    double d2[MAXD];
    for (int i = 0; i < d - 2; i++) d2[i] = dv[i + 1] - dv[i];
    double f7 = robust_zmax(d2, d - 2, z);
    f[0] = f1; f[1] = f2; f[2] = f3; f[3] = f4; f[4] = f5; f[5] = f6; f[6] = f7;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw = 0, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || memcmp(wb, "ARS1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, nf;
    memcpy(&d, wb + 4, 4); memcpy(&nf, wb + 8, 4);
    if (d != MAXD || nf != 7 || nf < 1 ||
        nw != 12L + 3L * nf * 8 + 8) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 12);
    const double *sd = mu + nf;
    const double *W = sd + nf;
    double bias;
    memcpy(&bias, W + nf, 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double f[7], logit = bias;
        features(xi, d, f);
        for (int j = 0; j < nf; j++) logit += W[j] * (f[j] - mu[j]) / sd[j];
        unsigned char cls = logit > 0.0 ? 1 : 0;
        unsigned char rec[5] = {1, 0, 0, 0, cls};
        fwrite(rec, 1, 5, stdout);
    }
    return 0;
}
```