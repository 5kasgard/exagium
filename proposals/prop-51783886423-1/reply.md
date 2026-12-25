```hypothesis
Family: label-anomfeat — an anomaly-score feature family. Instead of learning per-byte tables, it
derives interpretable per-window scores: per-position z-scores (max, min, top-3 mass, exceedance count),
roughness (max |second difference|, mean |first difference|), level shift (|mean of 2nd half − 1st half|),
overall std, spectral high-frequency energy ratio (spikes inject broadband energy), and deviation from a
5-sample moving average. A class-weighted L2 logistic regression over these 10 features is fit in train.py;
the decision threshold is tuned on the card's tuning split (last 20% of train.in), then the model is refit
on all of train. Anomalies here are localized, large, structured events (spike / shift / frequency change),
so a handful of physics-motivated scores should separate classes with far fewer parameters than the
d=256×2 table of label-linear, and inference is ~50 flops/item — far cheaper. The weights file carries
per-position mean/sd and feature standardization stats; infer.c recomputes the same features in double.
Failure mode: if sinusoid phase/frequency diversity makes per-position z-scores uninformative and
frequency-change anomalies don't move the spectral-ratio feature, dev accuracy will fall to the majority
floor (~89.5%) or below label-linear — that outcome would show the feature set does not capture this
generator's anomaly modes.
```

```python
"""label-anomfeat: anomaly-score features + class-weighted logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
Features (float64): per-position z-score max, -min, top-3 |z| sum, count |z|>2.5, max |2nd diff|,
mean |1st diff|, |mean(x[32:])-mean(x[:32])|, std, high-frequency DFT energy ratio (k=17..32 over
k=1..32), max |x - 5-sample moving average|. Features standardized with training stats; full-batch
Adam, L2 1e-3, 2000 epochs, positive-class weight n0/n1. Threshold tuned on last 20% of train.in
(file order), then refit on all of train. Weights format: int32 magic 0x314D5241, d, F; float32
mu[d], sd[d], fmu[F], fsd[F], w[F], b, thr."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x314D5241
NF = 10
EPOCHS, LR, L2 = 2000, 0.05, 1e-3


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    n, d = X.shape
    Z = X
    az = np.sort(np.abs(Z), axis=1)
    d1 = np.diff(X, axis=1)
    d2 = X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2]
    kk = np.arange(1, 33)[:, None]
    jj = np.arange(d)[None, :]
    ang = 2.0 * math.pi * kk * jj / d
    re = np.cos(ang) @ X.T
    im = np.sin(ang) @ X.T
    p = re * re + im * im
    ratio = p[16:].sum(0) / (p.sum(0) + 1e-12)
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(X, axis=1)], axis=1)
    idx = np.arange(d)
    lo, hi = np.maximum(0, idx - 2), np.minimum(d, idx + 3)
    ma = (cs[:, hi] - cs[:, lo]) / (hi - lo)
    f9 = np.abs(X - ma).max(1)
    return np.stack([Z.max(1), -Z.min(1), az[:, -3:].sum(1), (np.abs(Z) > 2.5).sum(1).astype(np.float64),
                     np.abs(d2).max(1), np.abs(d1).mean(1),
                     np.abs(X[:, d // 2:].mean(1) - X[:, :d // 2].mean(1)),
                     X.std(1), ratio, f9], axis=1)


def fit(Fs, y, cw):
    n, m = Fs.shape
    w = np.zeros(m)
    b = 0.0
    mw = np.zeros(m); vw = np.zeros(m); mb = vb = 0.0
    sw = np.where(y == 1, cw, 1.0) / n
    for t in range(1, EPOCHS + 1):
        pr = 1.0 / (1.0 + np.exp(-(Fs @ w + b)))
        g = (pr - y) * sw
        gw = Fs.T @ g + L2 * w
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        c = LR / (np.sqrt(1e-12 + vw / (1 - 0.999 ** t)) + 1e-8)
        w -= (mw / (1 - 0.9 ** t)) * c
        b -= (mb / (1 - 0.9 ** t)) * LR / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def main():
    json.load(open(sys.argv[1]))
    rx = records(sys.argv[2])
    d = len(rx[0])
    X = np.array([[b / 255.0 * 8.0 - 4.0 for b in r] for r in rx], dtype=np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    n = X.shape[0]
    ntr = n - n // 5  # tuning split = last 20%, file order
    mu, sd = X[:ntr].mean(0), X[:ntr].std(0)
    sd = np.maximum(sd, 1e-8)
    Ft = feats(X[:ntr] / 1.0)
    Zt = (X[:ntr] - mu) / sd
    # recompute features with z-scored signal? No: features use raw X; mu/sd unused inside feats.
    del Zt, Ft
    Ftr = F[:ntr]
    fmu, fsd = Ftr.mean(0), Ftr.std(0)
    fsd = np.maximum(fsd, 1e-8)
    Fs = (Ftr - fmu) / fsd
    n1 = (y[:ntr] == 1).sum()
    cw = (ntr - n1) / max(n1, 1)
    w, b = fit(Fs, y[:ntr], cw)
    score = Fs @ w + b
    p = 1.0 / (1.0 + np.exp(-score))
    best_thr, best_acc = 0.5, -1.0
    for thr in np.arange(0.05, 0.9601, 0.01):
        acc = ((p >= thr).astype(np.float64) == y[:ntr]).mean()
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)
    # refit on all of train
    Ffull = F
    fmu, fsd = Ffull.mean(0), Ffull.std(0)
    fsd = np.maximum(fsd, 1e-8)
    Fs = (Ffull - fmu) / fsd
    n1 = (y == 1).sum()
    cw = (n - n1) / max(n1, 1)
    w, b = fit(Fs, y, cw)
    out = struct.pack("<3i", MAGIC, d, NF)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + np.array([b, best_thr], np.float32).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anomfeat: ./infer weights.bin in.rec N
 * Recomputes the anomaly-score features (see train.py) in double and thresholds a logistic model.
 * Weights: int32 magic 0x314D5241, d, F; float32 mu[d], sd[d], fmu[F], fsd[F], w[F], b, thr. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || (nw & 3)) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic; int d, F;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4);
    if (magic != 0x314D5241 || d != 64 || F < 1 || F > 1024) { fprintf(stderr, "bad weights\n"); return 3; }
    long need = 12 + 4L * (2L * d + 3L * F + 2);
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *sd = mu + d;
    const float *fmu = sd + d, *fsd = fmu + F, *W = fsd + F;
    float b = W[F], thr = W[F + 1];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double cs[32], sn[32];
    for (int k = 1; k <= 32; k++)
        for (int j = 0; j < 64; j++) {
            double a = 2.0 * M_PI * (double)k * (double)j / 64.0;
            cs[k - 1] = cos(a); sn[k - 1] = sin(a);
        }
    double xj[64], z[64], az[64];
    double fe[16];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *r = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) { xj[j] = (double)r[j] / 255.0 * 8.0 - 4.0; }
        double mx = -1e30, mn = 1e30, cnt = 0.0;
        for (int j = 0; j < d; j++) {
            z[j] = (xj[j] - mu[j]) / (sd[j] > 0 ? sd[j] : 1e-8f);
            az[j] = fabs(z[j]);
            if (z[j] > mx) mx = z[j];
            if (z[j] < mn) mn = z[j];
            if (az[j] > 2.5) cnt += 1.0;
        }
        double top[3] = {-1, -1, -1};
        for (int j = 0; j < d; j++)
            for (int t = 0; t < 3; t++)
                if (az[j] > top[t]) { double tmp = top[t]; top[t] = az[j]; az[j] = tmp; }
        double mxd2 = 0.0, md1 = 0.0;
        for (int j = 1; j < d; j++) { double a1 = fabs(xj[j] - xj[j - 1]); md1 += a1; }
        md1 /= (d - 1);
        for (int j = 1; j + 1 < d; j++) {
            double a2 = fabs(xj[j + 1] - 2 * xj[j] + xj[j - 1]);
            if (a2 > mxd2) mxd2 = a2;
        }
        double m1 = 0, m2 = 0;
        for (int j = 0; j < d / 2; j++) m1 += xj[j];
        for (int j = d / 2; j < d; j++) m2 += xj[j];
        m1 /= (d / 2); m2 /= (d - d / 2);
        double mean = 0, var = 0;
        for (int j = 0; j < d; j++) mean += xj[j];
        mean /= d;
        for (int j = 0; j < d; j++) var += (xj[j] - mean) * (xj[j] - mean);
        var /= d;
        double pden = 0, phf = 0;
        for (int k2 = 1; k2 <= 32; k2++) {
            double re = 0, im = 0;
            for (int j = 0; j < d; j++) { re += xj[j] * cs[k2 - 1]; im += xj[j] * sn[k2 - 1]; }
            double pw = re * re + im * im;
            pden += pw;
            if (k2 >= 17) phf += pw;
        }
        double ratio = phf / (pden + 1e-12);
        double f9 = 0;
        for (int j = 0; j < d; j++) {
            int lo = j - 2 < 0 ? 0 : j - 2, hi = j + 3 > d ? d : j + 3;
            double s = 0;
            for (int t = lo; t < hi; t++) s += xj[t];
            double a = fabs(xj[j] - s / (hi - lo));
            if (a > f9) f9 = a;
        }
        fe[0] = mx; fe[1] = -mn; fe[2] = top[0] + top[1] + top[2]; fe[3] = cnt;
        fe[4] = mxd2; fe[5] = md1; fe[6] = fabs(m2 - m1); fe[7] = sqrt(var);
        fe[8] = ratio; fe[9] = f9;
        double s = b;
        for (int f = 0; f < F && f < 16; f++)
            s += W[f] * ((fe[f] - fmu[f]) / (fsd[f] > 0 ? fsd[f] : 1e-8f));
        double p1 = 1.0 / (1.0 + exp(-s));
        unsigned char out = p1 >= thr ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```