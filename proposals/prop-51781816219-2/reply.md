```hypothesis
Family: label-featlin — a fixed, hand-engineered feature extractor for 64-sample windows (mean, std, linear-fit slope, residual std, max |residual| (spike detector), first-half vs second-half mean shift (level-shift detector), first-difference max/mean, and DFT power at k=1..8 (frequency-change detector)) followed by a standardized, class-weighted logistic regression trained with full-batch Adam in numpy.
Why it should win: the three anomaly types (spike, level shift, frequency change) are each directly captured by one or two engineered features, while label-linear must learn them from 64 independent per-byte tables with no notion of time order. Inference is ~30 flops per item, far cheaper than the 64×W table dot product of label-linear.
Failure mode: if dev accuracy of the feature model is <= label-linear's, the sinusoid/noise structure is not captured by these features and the family should be dropped.
```

```python
"""label-featlin: engineered window features + standardized logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, numpy only)
Features (16): mean, std, linear-fit slope, residual std, max|residual|, second-half minus
first-half mean, max|first diff|, mean|first diff|, DFT power at k=1..8.
Weights file: int32 magic 0x31464531, int32 F, then float32 mu[F], sd[F], W[F], b."""
import json, math, struct, sys

import numpy as np

SEED = 1
ITERS, LR = 3000, 0.05
F = 16


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(B):
    # B: (n,64) uint8 -> (n,16) float64
    x = (B.astype(np.float64) - 127.5) * (8.0 / 255.0)
    n, d = x.shape
    i = np.arange(d, dtype=np.float64)
    ic = i - (d - 1) / 2.0
    mean = x.mean(1)
    xc = x - mean[:, None]
    std = np.sqrt((xc * xc).mean(1)) + 1e-12
    denom = (ic * ic).sum()
    slope = (xc @ ic) / denom
    resid = xc - slope[:, None] * ic
    rstd = np.sqrt((resid * resid).mean(1)) + 1e-12
    rmax = np.abs(resid).max(1)
    half = x[:, d // 2:].mean(1) - x[:, : d // 2].mean(1)
    dif = np.diff(x, axis=1)
    dmax = np.abs(dif).max(1)
    dmean = np.abs(dif).mean(1)
    t = 2.0 * math.pi * np.arange(d) / d
    pows = []
    for k in range(1, 9):
        cs = xc @ np.cos(k * t)
        sn = xc @ np.sin(k * t)
        pows.append((cs * cs + sn * sn) / d)
    return np.column_stack([mean, std, slope, rstd, rmax, half, dmax, dmean] + pows)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    B = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    X = feats(B)
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = (X - mu) / sd
    Z = np.column_stack([Z, np.ones(n)])
    # class weighting: modest upweight of the rare class
    w = np.where(y == 1, (n / max(1, (y == 1).sum())) ** 0.5, 1.0)
    w /= w.mean()
    rng = np.random.default_rng(SEED)
    p = np.zeros(F + 1, np.float64)
    m = np.zeros(F + 1); v = np.zeros(F + 1)
    for t in range(1, ITERS + 1):
        s = Z @ p
        # numerically stable sigmoid
        pr = np.where(s >= 0, 1.0 / (1.0 + np.exp(-np.clip(s, -60, 60))),
                      np.exp(np.clip(s, -60, 60)) / (1.0 + np.exp(np.clip(s, -60, 60))))
        g = Z.T @ ((pr - y) * w) / n
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    W, b = p[:F], p[F]
    out = struct.pack("<2i", 0x31464531, F)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + np.array([b], "<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlin: ./infer weights.bin in.rec N
 * Reads 64-byte records, computes the 16 engineered features, applies the stored
 * standardized logistic weights, writes one class byte per record.
 * Weights: int32 magic 0x31464531, int32 F, float32 mu[F], sd[F], W[F], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 64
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
    uint32_t k = buf[*pos] | buf[*pos+1] << 8 | buf[*pos+2] << 16 | (uint32_t)buf[*pos+3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static float getf(const unsigned char *b, long off) {
    float v; memcpy(&v, b + off, 4); return v;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    int32_t magic, F;
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&magic, w, 4); memcpy(&F, w + 4, 4);
    if (magic != 0x31464531 || F < 1 || F > MAXF ||
        nw != 8 + 4L * (3 * (long)F + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    long off = 8;
    const float *mu = (const float *)(w + off); off += 4L * F;
    const float *sd = (const float *)(w + off); off += 4L * F;
    const float *W  = (const float *)(w + off); off += 4L * F;
    float b = getf(w, off);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double xf[MAXD], cosv[MAXD], sinv[MAXD];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *r = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        long d = k;
        double mean = 0.0;
        for (long j = 0; j < d; j++) { xf[j] = ((double)r[j] - 127.5) * (8.0 / 255.0); mean += xf[j]; }
        mean /= d;
        double icc = 0.0, xd = 0.0, num = 0.0;
        double ic = (d - 1) / 2.0;
        for (long j = 0; j < d; j++) {
            double c = (double)j - ic;
            icc += c * c;
            double v = xf[j] - mean;
            xd += v * v;
            num += v * c;
        }
        double std = sqrt(xd / d) + 1e-12;
        double slope = num / icc;
        double rs2 = 0.0, rmax = 0.0, half = 0.0, dmax = 0.0, dmean = 0.0;
        for (long j = 0; j < d; j++) {
            double rr = (xf[j] - mean) - slope * ((double)j - ic);
            rs2 += rr * rr;
            if (fabs(rr) > rmax) rmax = fabs(rr);
            half += (j >= d / 2) ? xf[j] : -xf[j];
            if (j + 1 < d) {
                double dv = fabs(xf[j+1] - xf[j]);
                if (dv > dmax) dmax = dv;
                dmean += dv;
            }
        }
        double rstd = sqrt(rs2 / d) + 1e-12;
        half = half / (d - d / 2) + ((d % 2) ? 0.0 : 0.0); /* half = mean2 - mean1 */
        /* recompute exactly: mean second half minus mean first half */
        double s2 = 0.0, s1 = 0.0;
        for (long j = 0; j < d; j++) { if (j >= d / 2) s2 += xf[j]; else s1 += xf[j]; }
        half = s2 / (d - d / 2) - s1 / (double)(d / 2);
        dmean /= (d - 1);
        double feat[MAXF]; int fi = 0;
        feat[fi++] = mean; feat[fi++] = std; feat[fi++] = slope; feat[fi++] = rstd;
        feat[fi++] = rmax; feat[fi++] = half; feat[fi++] = dmax; feat[fi++] = dmean;
        for (int kk = 1; kk <= 8 && fi < F; kk++) {
            double cs = 0.0, sn = 0.0;
            for (long j = 0; j < d; j++) {
                double a = 2.0 * M_PI * kk * (double)j / (double)d;
                cs += (xf[j] - mean) * cos(a);
                sn += (xf[j] - mean) * sin(a);
            }
            feat[fi++] = (float)((cs * cs + sn * sn) / d);
        }
        double s = b;
        for (int j = 0; j < F; j++)
            s += W[j] * ((feat[j] - mu[j]) / (sd[j] > 0 ? sd[j] : 1e-12f));
        unsigned char out = (s >= 0.0) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```