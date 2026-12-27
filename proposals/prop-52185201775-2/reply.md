```hypothesis
Family: label-feat-fft — hand-crafted signal-processing features (robust outlier score, best split-point mean
shift, half-window mean shift, zero-crossing-rate asymmetry, per-half DFT magnitude differences at k=1..8,
first/second-difference maxima, dispersion) fed to a class-weighted logistic regression.
Why: the anomalies are generative (spike, level shift, frequency change), so detectors matched to those three
mechanisms should separate classes far better than a linear model on raw quantized bytes, which must learn the
same statistics implicitly. The feature layer is cheap: O(d) per item with two 32-point DFTs, so per-item cost
stays near label-linear's.
Result showing failure: dev accuracy no better than label-linear (or clearly below ~0.95), meaning the three
anomaly types are not captured by these statistics.
```

```python
"""label-feat-fft: hand-crafted anomaly features + class-weighted logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, single thread)
Features (computed on dequantized x = b*8/255 - 4):
 f0 robust outlier z (max |x-med| / (1.4826*MAD)), f1 best split-point mean shift, f2 half-mean shift,
 f3 |zero-crossing-rate(last half) - zero-crossing-rate(first half)|, f4..f11 |DFT_k(first32)-DFT_k(last32)|/32
 for k=1..8 (mean-removed), f12 max |2nd difference|, f13 std, f14 max |1st difference|, f15 range (all /sd).
Weights: int32 magic 0x46545431, nf, C, D; float32 mu[nf], sd[nf], W[nf][C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC, D, NF, EPOCHS, LR, L2 = 0x46545431, 64, 16, 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    mean = x.mean(1)
    sd = x.std(1)
    sdp = sd + 1e-6
    med = np.median(x, 1, keepdims=True)
    dev = np.abs(x - med)
    f0 = dev.max(1) / (1.4826 * np.median(dev, 1) + 1e-6)
    P = np.cumsum(x, 1)
    ts = np.arange(8, 57)
    L = P[:, ts - 1] / ts
    R = (P[:, -1:] - P[:, ts - 1]) / (64 - ts)
    f1 = np.abs(L - R).max(1) / sdp
    f2 = np.abs(x[:, 32:].mean(1) - x[:, :32].mean(1)) / sdp
    y = x - mean[:, None]
    zc = (y[:, :-1] * y[:, 1:] < 0)
    f3 = np.abs(zc[:, 32:].sum(1).astype(np.float64) - zc[:, :32].sum(1)) / 31.0
    A = np.fft.rfft(y[:, :32], axis=1)
    B = np.fft.rfft(y[:, 32:], axis=1)
    fk = [np.abs(A[:, k] - B[:, k]) / 32.0 / sdp for k in range(1, 9)]
    d1 = np.abs(np.diff(x, 1, 1)).max(1)
    d2 = np.abs(np.diff(x, 2, 1)).max(1)
    f12, f13, f14 = d2 / sdp, sd, d1 / sdp
    f15 = (x.max(1) - x.min(1)) / sdp
    cols = [f0, f1, f2, f3] + fk + [f12, f13, f14, f15]
    return np.stack(cols, 1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(y)
    f = feats(X)
    mu = f.mean(0)
    s = f.std(0)
    s = np.where(s < 1e-9, 1.0, s)
    Z = (f - mu) / s
    npos = max(float(y.sum()), 1.0)
    nneg = max(float(n - y.sum()), 1.0)
    wt = np.where(y == 1, n / (2.0 * npos), n / (2.0 * nneg))
    Y1 = (np.arange(C) == y[:, None]).astype(np.float64)
    w = np.zeros((NF, C))
    b = np.zeros(C)
    mw, vw = np.zeros_like(w), np.zeros_like(w)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    for t in range(1, EPOCHS + 1):
        lg = Z @ w + b
        lg -= lg.max(1, keepdims=True)
        p = np.exp(lg)
        p /= p.sum(1, keepdims=True)
        g = (p - Y1) * wt[:, None] / n
        gw = Z.T @ g + L2 * w
        gb = g.sum(0)
        mw = 0.9 * mw + 0.1 * gw
        vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, NF, C, D)
    out += mu.astype("<f4").tobytes() + s.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-feat-fft inference: ./infer weights.bin in.rec N
 * Recomputes the same 16 features per 64-byte window as train.py (double precision), z-scores them with the
 * stored mu/sd and takes the argmax class (first max wins). Output: one byte per record (the class index).
 * Weights: int32 magic 0x46545431, nf, C, D; float32 mu[nf], sd[nf], W[nf][C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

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

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void features(const unsigned char *qb, const float *mu, const float *sd, int nf, double *z) {
    double x[64], y[64], srt[64], dev[64], f[16];
    for (int i = 0; i < 64; i++) x[i] = qb[i] * (8.0 / 255.0) - 4.0;
    double mean = 0.0;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0;
    double var = 0.0;
    for (int i = 0; i < 64; i++) { double d = x[i] - mean; var += d * d; }
    var /= 64.0;
    double sdv = sqrt(var), sdp = sdv + 1e-6;
    memcpy(srt, x, sizeof srt);
    qsort(srt, 64, sizeof(double), cmp_d);
    double med = 0.5 * (srt[31] + srt[32]);
    double mxdev = 0.0;
    for (int i = 0; i < 64; i++) { dev[i] = fabs(x[i] - med); if (dev[i] > mxdev) mxdev = dev[i]; }
    qsort(dev, 64, sizeof(double), cmp_d);
    double mad = 0.5 * (dev[31] + dev[32]);
    f[0] = mxdev / (1.4826 * mad + 1e-6);
    double P[65]; P[0] = 0.0;
    for (int i = 0; i < 64; i++) P[i + 1] = P[i] + x[i];
    double f1 = 0.0;
    for (int t = 8; t <= 56; t++) {
        double a = fabs(P[t] / t - (P[64] - P[t]) / (64 - t));
        if (a > f1) f1 = a;
    }
    f[1] = f1 / sdp;
    double mL = 0.0, mR = 0.0;
    for (int i = 0; i < 32; i++) { mL += x[i]; mR += x[32 + i]; }
    f[2] = fabs(mR - mL) / 32.0 / sdp;
    for (int i = 0; i < 64; i++) y[i] = x[i] - mean;
    int zc[63];
    for (int i = 0; i < 63; i++) zc[i] = (y[i] * y[i + 1] < 0.0);
    int zl = 0, zr = 0;
    for (int i = 0; i < 32; i++) zl += zc[i];
    for (int i = 32; i < 63; i++) zr += zc[i];
    f[3] = fabs((double)zr - (double)zl) / 31.0;
    for (int k = 1; k <= 8; k++) {
        double ar = 0, ai = 0, br = 0, bi = 0;
        for (int i = 0; i < 32; i++) {
            double th = 2.0 * M_PI * k * i / 32.0;
            double c = cos(th), s = sin(th);
            ar += y[i] * c;      ai -= y[i] * s;
            br += y[32 + i] * c; bi -= y[32 + i] * s;
        }
        double dr = ar - br, di = ai - bi;
        f[3 + k] = sqrt(dr * dr + di * di) / 32.0 / sdp;
    }
    double m1 = 0.0, m2 = 0.0;
    for (int i = 0; i < 63; i++) { double d = fabs(x[i + 1] - x[i]); if (d > m1) m1 = d; }
    for (int i = 0; i < 62; i++) { double d = fabs(x[i + 2] - 2.0 * x[i + 1] + x[i]); if (d > m2) m2 = d; }
    f[12] = m2 / sdp; f[13] = sdv; f[14] = m1 / sdp;
    double mn = x[0], mx = x[0];
    for (int i = 1; i < 64; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    f[15] = (mx - mn) / sdp;
    for (int j = 0; j < nf; j++) z[j] = (f[j] - (double)mu[j]) / (double)sd[j];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46545431) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], C = hd[2], D = hd[3];
    if (nf < 1 || nf > 1024 || C < 1 || C > 256 || D != 64 ||
        nw != 16L + 4L * (2L * nf + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + nf;
    const float *W = sd + nf, *b = W + (long)nf * C;
    unsigned char *xb = N ? slurp(argv[2], &nx) : NULL;
    double *z = malloc(sizeof(double) * nf);
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(xb, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, mu, sd, nf, z);
        for (int c = 0; c < C; c++) {
            double s = (double)b[c];
            for (int j = 0; j < nf; j++) s += z[j] * (double)W[(long)j * C + c];
            sc[c] = (float)s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```