```hypothesis
Family: label-fbam — a feature-binned additive model (sparse tabular "EBM-style"). train.py computes 10
hand-crafted time-series features per 64-sample window (robust z-spike score, half-mean shift, max first/second
difference z-scores, difference-energy ratios, half-std ratio, max linear-fit residual, outlier fraction,
rolling-mean range), bins each into 32 training-quantile bins, and fits a fully deterministic full-batch
logistic regression on the bin indicators (Adam, fixed iterations, no RNG). infer.c recomputes the features in C,
looks up the bin weights, and thresholds the log-odds.
Why: the three anomaly types (spike, level shift, frequency change) are simple statistical departures that these
features capture directly, whereas label-linear must learn them from 256-way raw byte tables with only ~380
positives; the additive binned model is far more sample-efficient and inference is ~10 feature computations.
A dev accuracy at or below label-linear would falsify the hypothesis; matching it with ~100x fewer inference
ops also counts.
```

```python
"""Feature-binned additive model (label-fbam) for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
10 time-series features per window, 32 quantile bins each, logistic regression on bin indicators.
Weights: int32 magic 0x46424131, int32 NF, int32 NB; double edges[NF][NB-1]; double W[NF][NB]; double bias."""
import json, struct, sys

import numpy as np

NF, NB = 10, 32
LR, L2, EPOCHS = 0.05, 1e-3, 400


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    y = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    F = np.empty((y.shape[0], NF))
    med = np.median(y, axis=1)
    mad = np.maximum(np.median(np.abs(y - med[:, None]), axis=1) * 1.4826, 1e-9)
    sd = np.maximum(y.std(axis=1), 1e-6)
    F[:, 0] = np.abs(y - med[:, None]).max(axis=1) / mad
    F[:, 1] = (y[:, 32:].mean(axis=1) - y[:, :32].mean(axis=1)) / sd
    d1 = np.diff(y, axis=1)
    d2 = np.diff(d1, axis=1)
    sd1 = np.maximum(d1.std(axis=1), 1e-6)
    sd2 = np.maximum(d2.std(axis=1), 1e-6)
    F[:, 2] = np.abs(d1).max(axis=1) / sd1
    F[:, 3] = np.abs(d2).max(axis=1) / sd2
    F[:, 4] = np.sqrt((d1 ** 2).mean(axis=1)) / sd
    F[:, 5] = np.sqrt((d2 ** 2).mean(axis=1)) / sd1
    F[:, 6] = y[:, 32:].std(axis=1) / (y[:, :32].std(axis=1) + 1e-6)
    ii = np.arange(64.0)
    im = ii.mean()
    iv = ((ii - im) ** 2).sum()
    bb = ((y - y.mean(axis=1, keepdims=True)) * (ii - im)[None, :]).sum(axis=1) / iv
    aa = y.mean(axis=1) - bb * im
    r = y - (aa[:, None] + bb[:, None] * ii[None, :])
    F[:, 7] = np.abs(r).max(axis=1) / np.maximum(r.std(axis=1), 1e-6)
    F[:, 8] = (np.abs(y - med[:, None]) > 3.0 * mad[:, None]).mean(axis=1)
    c = np.cumsum(np.pad(y, ((0, 0), (1, 0))), axis=1)
    rm = (c[:, 8:] - c[:, :-8]) / 8.0
    F[:, 9] = (rm.max(axis=1) - rm.min(axis=1)) / sd
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    edges = np.stack([np.quantile(F[:, f], np.arange(1, NB) / NB) for f in range(NF)])
    G = np.stack([np.searchsorted(edges[f], F[:, f]) for f in range(NF)], axis=1)
    W = np.zeros((NF, NB))
    b = 0.0
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb = vb = 0.0
    rng = np.arange(NF)[None, :]
    for t in range(1, EPOCHS + 1):
        s = b + W[rng, G].sum(axis=1)
        p = 1.0 / (1.0 + np.exp(-s))
        g = p - y
        gW = np.stack([np.bincount(G[:, f], weights=g, minlength=NB) for f in range(NF)]) + L2 * W
        gb = g.sum()
        mW = 0.9 * mW + 0.1 * gW
        vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", 0x46424131, NF, NB)
    out += edges.astype("<d").tobytes()
    out += W.astype("<d").tobytes()
    out += struct.pack("<d", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Feature-binned additive model (label-fbam): ./infer weights.bin in.rec N
 * Recomputes the 10 time-series features, bins them, sums log-odds weights, outputs 1 byte (0/1).
 * Weights format: int32 magic 0x46424131, int32 NF, int32 NB; double edges[NF][NB-1]; double W[NF][NB]; double bias. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 10
#define NB 32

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

static double median64(double *a) {
    for (int i = 1; i < 64; i++) { double k = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > k) { a[j + 1] = a[j]; j--; } a[j + 1] = k; }
    return (a[31] + a[32]) / 2.0;
}

static double meanv(const double *y, int lo, int hi) {
    double s = 0; for (int i = lo; i < hi; i++) s += y[i]; return s / (hi - lo);
}

static double stdv(const double *y, int lo, int hi) {
    int n = hi - lo; double m = meanv(y, lo, hi), s = 0;
    for (int i = lo; i < hi; i++) { double d = y[i] - m; s += d * d; }
    return sqrt(s / n);
}

static void features(const unsigned char *x, double *F) {
    double y[64], t[64], d1[63], d2[62], ad[64];
    for (int i = 0; i < 64; i++) y[i] = x[i] / 255.0 * 8.0 - 4.0;
    for (int i = 0; i < 64; i++) t[i] = y[i];
    double med = median64(t);
    for (int i = 0; i < 64; i++) ad[i] = fabs(y[i] - med);
    for (int i = 0; i < 64; i++) t[i] = ad[i];
    double mad = median64(t) * 1.4826; if (mad < 1e-9) mad = 1e-9;
    double sd = stdv(y, 0, 64); if (sd < 1e-6) sd = 1e-6;
    double zmax = 0, cnt = 0;
    for (int i = 0; i < 64; i++) {
        double z = fabs(y[i] - med) / mad;
        if (z > zmax) zmax = z;
        if (z > 3.0) cnt += 1;
    }
    F[0] = zmax;
    F[1] = (meanv(y, 32, 64) - meanv(y, 0, 32)) / sd;
    for (int i = 0; i < 63; i++) d1[i] = y[i + 1] - y[i];
    for (int i = 0; i < 62; i++) d2[i] = d1[i + 1] - d1[i];
    double m1 = 0, s1 = 0, m2 = 0, s2 = 0;
    for (int i = 0; i < 63; i++) { m1 += d1[i]; s1 += d1[i] * d1[i]; }
    m1 /= 63.0; s1 = sqrt((s1 - 63.0 * m1 * m1) / 63.0); if (s1 < 1e-6) s1 = 1e-6;
    for (int i = 0; i < 62; i++) { m2 += d2[i]; s2 += d2[i] * d2[i]; }
    m2 /= 62.0; s2 = sqrt((s2 - 62.0 * m2 * m2) / 62.0); if (s2 < 1e-6) s2 = 1e-6;
    double a1 = 0, a2 = 0;
    for (int i = 0; i < 63; i++) { if (fabs(d1[i]) > a1) a1 = fabs(d1[i]); a2 += d1[i] * d1[i]; }
    F[2] = a1 / s1;
    F[4] = sqrt(a2 / 63.0) / sd;
    a1 = 0; a2 = 0;
    for (int i = 0; i < 62; i++) { if (fabs(d2[i]) > a1) a1 = fabs(d2[i]); a2 += d2[i] * d2[i]; }
    F[3] = a1 / s2;
    F[5] = sqrt(a2 / 62.0) / s1;
    F[6] = stdv(y, 32, 64) / (stdv(y, 0, 32) + 1e-6);
    double im = 31.5, iv = 21840.0, ym = meanv(y, 0, 64), num = 0;
    for (int i = 0; i < 64; i++) num += (y[i] - ym) * ((double)i - im);
    double b = num / iv, a = ym - b * im, rmax = 0;
    double r[64]; double rs = 0;
    for (int i = 0; i < 64; i++) { r[i] = y[i] - (a + b * (double)i); if (fabs(r[i]) > rmax) rmax = fabs(r[i]); rs += r[i] * r[i]; }
    double rm = 0; for (int i = 0; i < 64; i++) rm += r[i]; rm /= 64.0;
    double rsd = sqrt(rs / 64.0 - rm * rm); if (rsd < 1e-6) rsd = 1e-6;
    F[7] = rmax / rsd;
    F[8] = cnt / 64.0;
    double c[65]; c[0] = 0;
    for (int i = 0; i < 64; i++) c[i + 1] = c[i] + y[i];
    double rmin = 1e300, rmax2 = -1e300;
    for (int i = 0; i <= 56; i++) {
        double v = (c[i + 8] - c[i]) / 8.0;
        if (v < rmin) rmin = v;
        if (v > rmax2) rmax2 = v;
    }
    F[9] = (rmax2 - rmin) / sd;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    long need = 12 + (long)NF * (2 * NB - 1) * 8;
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t magic, nf, nb;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4); memcpy(&nb, wb + 8, 4);
    if (magic != 0x46424131 || nf != NF || nb != NB) { fprintf(stderr, "bad weights\n"); return 3; }
    const double *edges = (const double *)(wb + 12);
    const double *W = edges + (long)NF * (NB - 1);
    const double *bias = W + (long)NF * NB;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, F);
        double s = *bias;
        for (int f = 0; f < NF; f++) {
            int b = 0;
            while (b < NB - 1 && edges[(long)f * (NB - 1) + b] < F[f]) b++;
            s += W[(long)f * NB + b];
        }
        unsigned char out = s > 0.0 ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```