```hypothesis
Family: label-specfeat — a fixed feature extractor of signal statistics (robust spike score, first/second
difference stats, multi-split level-shift means, and a 12-bin DFT power profile with off-peak/high-frequency
ratios) feeding a class-weighted logistic regression trained in numpy.
Why: the three anomaly types are exactly what these features isolate — an 8sd spike is caught by the
median/MAD score, a level shift by the split means and difference stats, a frequency change by the DFT
profile — while a raw-byte linear model must learn sinusoid-invariant detectors from scratch. Features are
computed identically in C, so inference is ~1k flops/item (cheaper than the 64x256 table lookups of
label-linear) with a tiny weights file.
Failure mode: if the injected anomalies are not separable by these statistics (e.g. subtle frequency changes
that the 12-bin DFT misses), dev accuracy will fall to/below the majority floor (~0.895) or below label-linear;
that would falsify the hypothesis. Hyperparameters are fixed defaults, so no tuning split is used.
```

```python
"""Spectral-statistical feature family for the anomaly label task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, no RNG, single thread)
Fixed 64-sample feature extractor: mean, std, MAD-based spike score, |d1|/|d2| stats, level-shift split
means (b = 8..56 step 8), log DFT power for k = 1..12, off-peak ratio, argmax bin, high-frequency ratio.
Class-weighted L2 logistic regression, full-batch Adam, fixed iterations. No tuning split needed.
weights.bin: int32 magic 0x314C4546, nf, C; float32 mu[nf], sd[nf], W[nf][C], b[C]."""
import json, struct, sys

import numpy as np

SEED, LR, L2, ITERS, EPS = 1, 0.05, 1e-3, 600, 1e-12
MAGIC = 0x314C4546
D = 64


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = np.asarray(X, np.float64)
    v = X * (8.0 / 255.0) - 4.0
    n = v.shape[0]
    med = np.median(v, 1, keepdims=True)
    mad = np.median(np.abs(v - med), 1)
    spike = np.abs(v - med).max(1) / (1.4826 * mad + 1e-6)
    d1 = np.diff(v, 1, axis=1)
    d2 = np.diff(d1, 1, axis=1)
    f = [v.mean(1), v.std(1), spike,
         np.abs(d1).mean(1), np.abs(d1).max(1), d1.std(1),
         np.abs(d2).mean(1), np.abs(d2).max(1),
         v[:, 32:].mean(1) - v[:, :32].mean(1)]
    for b in range(8, 64, 8):
        f.append(v[:, b:].mean(1) - v[:, :b].mean(1))
    j = np.arange(D)
    pw = np.empty((n, 12))
    for k in range(1, 13):
        ang = 2.0 * np.pi * k * j / float(D)
        cs, sn = v @ np.cos(ang), v @ np.sin(ang)
        pw[:, k - 1] = cs * cs + sn * sn
    ps = np.sort(pw, 1)
    tot = pw.sum(1)
    f += [np.log(pw + EPS)[:, k] for k in range(12)]
    f.append(1.0 - (ps[:, -1] + ps[:, -2]) / (tot + EPS))
    f.append(pw.argmax(1).astype(np.float64) + 1.0)
    f.append(pw[:, 6:].sum(1) / (tot + EPS))
    return np.stack(f, 1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    F = feats(X)
    nf = F.shape[1]
    mu = F.mean(0)
    sd = np.maximum(F.std(0), 1e-9)
    Z = ((F - mu) / sd).astype(np.float64)
    n = len(y)
    n1 = max(1, int((y == 1).sum()))
    n0 = max(1, n - n1)
    cw = np.where(y == 1, n / (2.0 * n1), n / (2.0 * n0))
    w = np.zeros((nf, C))
    b = np.zeros(C)
    mw = np.zeros_like(w); vw = np.zeros_like(w)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    idx = np.arange(n)
    for t in range(1, ITERS + 1):
        s = Z @ w + b
        s -= s.max(1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(1, keepdims=True)
        P[idx, y] -= 1.0
        P *= (cw / n)[:, None]
        gw = Z.T @ P + L2 * w
        gb = P.sum(0)
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = (struct.pack("<3i", MAGIC, nf, C)
           + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
           + w.astype("<f4").tobytes() + b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Spectral-statistical feature family: ./infer weights.bin in.rec N
 * Recomputes the fixed 64-sample features in C (must match train.py's numpy), standardizes with the
 * stored mu/sd, and emits the argmax class byte. Weights: int32 magic, nf, C; float32 mu, sd, W, b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define PI 3.14159265358979323846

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

static void sort64(double *a) {
    for (int i = 1; i < D; i++) {
        double key = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > key) { a[j + 1] = a[j]; j--; }
        a[j + 1] = key;
    }
}

static void features(const unsigned char *x, double *f) {
    double v[D], s[D], a[D], d1[D - 1], d2[D - 2], pw[12];
    for (int j = 0; j < D; j++) v[j] = x[j] * (8.0 / 255.0) - 4.0;
    double mean = 0.0;
    for (int j = 0; j < D; j++) mean += v[j];
    mean /= D;
    double var = 0.0;
    for (int j = 0; j < D; j++) var += (v[j] - mean) * (v[j] - mean);
    var /= D;
    memcpy(s, v, sizeof s); sort64(s);
    double med = 0.5 * (s[31] + s[32]);
    for (int j = 0; j < D; j++) a[j] = fabs(v[j] - med);
    memcpy(s, a, sizeof s); sort64(s);
    double mad = 0.5 * (s[31] + s[32]);
    double spike = 0.0;
    for (int j = 0; j < D; j++) if (fabs(v[j] - med) > spike) spike = fabs(v[j] - med);
    spike /= (1.4826 * mad + 1e-6);
    for (int j = 0; j < D - 1; j++) d1[j] = v[j + 1] - v[j];
    for (int j = 0; j < D - 2; j++) d2[j] = d1[j + 1] - d1[j];
    double m1 = 0.0, x1 = 0.0, s1 = 0.0;
    for (int j = 0; j < D - 1; j++) { m1 += fabs(d1[j]); if (fabs(d1[j]) > x1) x1 = fabs(d1[j]); s1 += d1[j] * d1[j]; }
    m1 /= (D - 1); double sd1 = sqrt(s1 / (D - 1) - (m1 - 0.0) * 0.0);
    { double mm = 0.0; for (int j = 0; j < D - 1; j++) mm += d1[j]; mm /= (D - 1); sd1 = sqrt(s1 / (D - 1) - mm * mm); }
    double m2 = 0.0, x2 = 0.0;
    for (int j = 0; j < D - 2; j++) { m2 += fabs(d2[j]); if (fabs(d2[j]) > x2) x2 = fabs(d2[j]); }
    m2 /= (D - 2);
    int fi = 0;
    f[fi++] = mean; f[fi++] = sqrt(var); f[fi++] = spike;
    f[fi++] = m1; f[fi++] = x1; f[fi++] = sd1;
    f[fi++] = m2; f[fi++] = x2;
    double sv = 0.0; for (int j = 32; j < D; j++) sv += v[j];
    f[fi++] = sv / (D - 32) - mean;
    for (int b = 8; b < 64; b += 8) {
        double lo = 0.0, hi = 0.0;
        for (int j = 0; j < b; j++) lo += v[j];
        for (int j = b; j < D; j++) hi += v[j];
        f[fi++] = hi / (D - b) - lo / b;
    }
    double tot = 0.0, m = -1.0, m2p = -1.0;
    for (int k = 1; k <= 12; k++) {
        double cs = 0.0, sn = 0.0;
        for (int j = 0; j < D; j++) {
            double ang = 2.0 * PI * k * j / (double)D;
            cs += v[j] * cos(ang); sn += v[j] * sin(ang);
        }
        pw[k - 1] = cs * cs + sn * sn;
        tot += pw[k - 1];
        if (pw[k - 1] > m) { m2p = m; m = pw[k - 1]; }
        else if (pw[k - 1] > m2p) m2p = pw[k - 1];
    }
    for (int k = 0; k < 12; k++) f[fi++] = log(pw[k] + 1e-12);
    f[fi++] = 1.0 - (m + m2p) / (tot + 1e-12);
    int am = 0;
    for (int k = 1; k < 12; k++) if (pw[k] > pw[am]) am = k;
    f[fi++] = (double)am + 1.0;
    double hf = 0.0;
    for (int k = 6; k < 12; k++) hf += pw[k];
    f[fi++] = hf / (tot + 1e-12);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x46 || wb[1] != 0x45 || wb[2] != 0x4C || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf, C;
    memcpy(&nf, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (nf < 1 || nf > 1024 || C < 1 || C > 256 ||
        nw != 12L + 4L * (2L * nf + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *sd = mu + nf;
    const float *W = sd + nf, *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * nf);
    double *sc = malloc(sizeof(double) * C);
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < nf; j++) s += ((f[j] - mu[j]) / sd[j]) * W[(long)j * C + c];
            sc[c] = s;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```