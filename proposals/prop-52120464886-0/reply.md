```hypothesis
Family: label-anofeat-log — a hand-crafted "anomaly feature" extractor (window statistics + spectrum) feeding a logistic head, instead of raw per-byte tables.
Why: the three anomaly types have crisp scalar signatures a linear model over 64 raw bytes must approximate with many table entries: spikes give a huge max |2nd difference| and max |x - median|; level shifts give a large half-to-half mean shift and max |1st difference|; frequency changes split the spectrum, so dominant-bin disagreement between the first and second half-DFT plus a low second-peak-ratio and a flattened normalized magnitude profile should fire. A logistic model over ~104 such features (z-scored window, DFT magnitudes, stats) trains in seconds, is fully deterministic, and inference is a single dot product — cheaper per item than the table family (which does 64 table lookups × C classes) and likely more accurate because the features are near-sufficient statistics for the injected anomaly types.
Cost: train does two short Adam fits (hyperparameter/threshold pick on the last-20% tuning split, final fit on all train); infer is O(d log d + d^2) doubles per item, ~4k flops.
Falsifier: if dev accuracy of the feature+logistic model does not exceed the label-linear table family (or match it at clearly lower ns/item), the scalar signatures are not separating the classes and the family should be dropped.
```

```python
"""label-anofeat-log: window-statistics + spectral features -> logistic regression for
fixed-size byte windows (anomaly windows).  Deterministic: fixed seeds, single thread.
python3 -s -P train.py card.json train.in train.key weights.bin
Hyperparameters (positive-class weight) and the decision threshold are chosen on the
card's tuning split (last 20% of train.in, file order), then the final model is fit
on all of train.
Weights format: int32 magic 0x31464541, int32 nfeat, then (nfeat+1) float64:
w[0..nfeat-1], final bias (standardization and threshold folded in; predict 1 iff
score > 0)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 3e-3, 1e-4, 64, 60
POS_GRID = (1.0, 2.0, 4.0)
MAGIC = 0x31464541


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats_row(b):
    x = np.asarray(b, dtype=np.float64)
    mu = x.mean()
    sd = x.std()
    s = sd if sd > 1e-12 else 1.0
    z = (x - mu) / s
    d1 = np.diff(x)
    d2 = np.diff(x, 2)
    med = np.median(x)
    hm1, hm2 = x[:32].mean(), x[32:].mean()
    F = np.fft.rfft(x)
    mag = np.abs(F[1:])                       # 32 magnitudes, k = 1..32
    tot = mag.sum()
    if tot <= 0:
        tot = 1.0
    top = int(mag.argmax())
    m2 = mag.copy()
    m2[top] = -1.0
    A = np.abs(np.fft.rfft(x[:32]))[1:]       # first half, k = 1..16
    B = np.abs(np.fft.rfft(x[32:]))[1:]       # second half, k = 1..16
    a, bb = int(A.argmax()), int(B.argmax())
    dd = abs(a - bb)
    dd = min(dd, 16 - dd)
    topv = mag[top] if mag[top] > 0 else 1.0
    head = np.array([mu / 255.0, sd / 255.0,
                     np.abs(x - med).max() / s,
                     np.abs(d2).max() / s,
                     np.abs(d1).max() / s,
                     (hm2 - hm1) / (s / math.sqrt(32.0)),
                     *(mag / tot).tolist(),
                     m2.max() / topv, dd / 8.0])
    return np.concatenate([head, z])


def fit(F, y, seed, po_weight):
    n, nf = F.shape
    rng = np.random.default_rng(seed)
    w = np.zeros(nf)
    b = 0.0
    m = np.zeros(nf)
    v = np.zeros(nf)
    mb = vb = 0.0
    t = 0
    sw = np.where(y == 1, po_weight, 1.0)
    sws = sw.sum()
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s0 in range(0, n, BATCH):
            idx = order[s0:s0 + BATCH]
            Xb, yb, wb = F[idx], y[idx], sw[idx]
            sc = Xb @ w + b
            p = 1.0 / (1.0 + np.exp(-np.clip(sc, -30.0, 30.0)))
            g = (p - yb) * wb
            gw = (Xb * g[:, None]).sum(0) / wb.sum() + L2 * w
            gb = g.sum() / wb.sum()
            t += 1
            m = 0.9 * m + 0.1 * gw
            v = 0.999 * v + 0.001 * gw * gw
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * gb * gb
            w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def main():
    card = json.load(open(sys.argv[1]))
    X = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    assert all(len(r) == d for r in X)
    F = np.stack([feats_row(r) for r in X])
    n, nf = F.shape
    ntr = n - n // 5                       # tuning split: last 20%, file order
    Ftr, ytr = F[:ntr], y[:ntr]
    Ftu, ytu = F[ntr:], y[ntr:]
    mu = Ftr.mean(0)
    sd = Ftr.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Ztr = (Ftr - mu) / sd
    Ztu = (Ftu - mu) / sd
    # pick positive-class weight and decision threshold on the tuning split
    best = (-1.0, POS_GRID[0], 0.5)
    for po in POS_GRID:
        w, b = fit(Ztr, ytr, SEED + int(po), po)
        sc = Ztu @ w + b
        p = 1.0 / (1.0 + np.exp(-np.clip(sc, -30.0, 30.0)))
        cand = np.unique(np.concatenate([p, [0.0, 1.0]]))
        for thr in cand:
            thr = min(max(thr, 1e-4), 1 - 1e-4)
            acc = ((p > thr).astype(np.int64) == ytu).mean()
            if acc > best[0] + 1e-12:
                best = (acc, po, float(thr))
    _, po, thr = best
    # final fit on all of train with the chosen settings
    muA = F.mean(0)
    sdA = F.std(0)
    sdA = np.where(sdA > 1e-12, sdA, 1.0)
    ZA = (F - muA) / sdA
    w, b = fit(ZA, y, SEED + int(po) + 1000, po)
    wstd = w / sdA
    bfin = b - float((w * muA / sdA).sum())
    thr = min(max(thr, 1e-4), 1 - 1e-4)
    bfin -= math.log(thr / (1.0 - thr))    # predict 1 iff score > 0
    out = struct.pack("<ii", MAGIC, nf) + np.concatenate([wstd, [bfin]]).astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat-log inference: ./infer weights.bin in.rec N
 * Recomputes the same window features as train.py (double precision) and applies a
 * single logistic dot product; predict 1 iff score > 0.  Output: one byte per record
 * (4-byte LE length 1, then the class byte).  Weights: int32 magic, int32 nfeat,
 * then (nfeat+1) float64. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define HALF 32
#define MAGIC 0x31464541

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

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw = 0, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || *(int32_t *)wb != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf = *(int32_t *)(wb + 4);
    if (nf != 6 + 32 + 2 + D || nw != 8 + 8L * (nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *W = (const double *)(wb + 8);
    double bias = W[nf];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * (size_t)nf);
    double xs[D], srt[D], mag[HALF], magA[HALF - 1], magB[HALF - 1];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *r = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        for (int t = 0; t < D; t++) xs[t] = (double)r[t];
        double mu = 0.0;
        for (int t = 0; t < D; t++) mu += xs[t];
        mu /= D;
        double ms = 0.0;
        for (int t = 0; t < D; t++) { double dv = xs[t] - mu; ms += dv * dv; }
        double sd = sqrt(ms / D);
        double s = sd > 1e-12 ? sd : 1.0;
        memcpy(srt, xs, sizeof(xs));
        qsort(srt, D, sizeof(double), cmp_dbl);
        double med = 0.5 * (srt[D / 2 - 1] + srt[D / 2]);
        double maxd1 = 0.0, maxd2 = 0.0;
        for (int t = 0; t + 1 < D; t++) { double a = fabs(xs[t + 1] - xs[t]); if (a > maxd1) maxd1 = a; }
        for (int t = 0; t + 2 < D; t++) {
            double a = fabs(xs[t + 2] - 2.0 * xs[t + 1] + xs[t]);
            if (a > maxd2) maxd2 = a;
        }
        double hm1 = 0.0, hm2 = 0.0;
        for (int t = 0; t < HALF; t++) { hm1 += xs[t]; hm2 += xs[t + HALF]; }
        hm1 /= HALF; hm2 /= HALF;
        /* full-window spectrum, k = 1..32 */
        double tot = 0.0;
        for (int kk = 1; kk <= HALF; kk++) {
            double re = 0.0, im = 0.0;
            for (int t = 0; t < D; t++) {
                double ang = 2.0 * M_PI * (double)kk * (double)t / (double)D;
                re += xs[t] * cos(ang);
                im -= xs[t] * sin(ang);
            }
            double m = sqrt(re * re + im * im);
            mag[kk - 1] = m;
            tot += m;
        }
        if (tot <= 0.0) tot = 1.0;
        int top = 0;
        for (int kk = 1; kk < HALF; kk++) if (mag[kk] > mag[top]) top = kk;
        double m2max = -1.0;
        for (int kk = 0; kk < HALF; kk++) if (kk != top && mag[kk] > m2max) m2max = mag[kk];
        double topv = mag[top] > 0.0 ? mag[top] : 1.0;
        /* half-window spectra, k = 1..16 */
        for (int kk = 1; kk < HALF; kk++) {
            double re1 = 0.0, im1 = 0.0, re2 = 0.0, im2 = 0.0;
            for (int t = 0; t < HALF; t++) {
                double ang = 2.0 * M_PI * (double)kk * (double)t / (double)HALF;
                re1 += xs[t] * cos(ang);         im1 -= xs[t] * sin(ang);
                re2 += xs[t + HALF] * cos(ang);  im2 -= xs[t + HALF] * sin(ang);
            }
            magA[kk - 1] = sqrt(re1 * re1 + im1 * im1);
            magB[kk - 1] = sqrt(re2 * re2 + im2 * im2);
        }
        int a = 0, bb = 0;
        for (int kk = 1; kk < HALF - 1; kk++) {
            if (magA[kk] > magA[a]) a = kk;
            if (magB[kk] > magB[bb]) bb = kk;
        }
        int dd = a > bb ? a - bb : bb - a;
        if (dd > HALF / 2) dd = HALF - dd;
        /* features: 6 stats, 32 normalized magnitudes, 2 spectral shape, 64 z-scores */
        int o = 0;
        f[o++] = mu / 255.0;
        f[o++] = sd / 255.0;
        double mx = 0.0;
        for (int t = 0; t < D; t++) { double a2 = fabs(xs[t] - med); if (a2 > mx) mx = a2; }
        f[o++] = mx / s;
        f[o++] = maxd2 / s;
        f[o++] = maxd1 / s;
        f[o++] = (hm2 - hm1) / (s / sqrt((double)HALF));
        for (int kk = 0; kk < HALF; kk++) f[o++] = mag[kk] / tot;
        f[o++] = m2max / topv;
        f[o++] = (double)dd / 8.0;
        for (int t = 0; t < D; t++) f[o++] = (xs[t] - mu) / s;
        double sc = bias;
        for (int j = 0; j < nf; j++) sc += W[j] * f[j];
        unsigned char cls = sc > 0.0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&cls, 1, 1, stdout);
    }
    free(f);
    return 0;
}
```