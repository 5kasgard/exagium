```hypothesis
Family "label-anostat": a hand-crafted statistical-feature linear classifier (logistic regression), a family not in the existing list.
Each 64-byte window is mapped to 310 interpretable features computed in fixed order: raw samples, first diffs and |diffs|, residuals from a 5-point moving average, per-segment (8x8) mean/std/slope, segment-mean jumps, zero-crossing rates, threshold counts on |diff| and |residual|, lag-1..8 autocorrelations overall and the |first-half minus second-half| difference.
Spikes give huge isolated |residual| and |diff| values; level shifts give one big diff plus segment-mean jumps; frequency changes change lag autocorrelation and zero-crossing rate between halves — so a linear model on these features separates the classes with far fewer parameters than a table/MLP.
Scoring folds standardization into the weights, so infer.c costs ~2-3k instructions/item, cheaper than label-linear's 2394 at hopefully higher accuracy (prior anomfeat-style features reached 0.975-0.986).
Failure signal: dev accuracy <= 0.9595 (label-linear) or no cheaper point on the front; then the feature set, not the model class, is the bottleneck.
```

```python
"""label-anostat: hand-crafted anomaly statistics + logistic regression for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 7, single thread)
Features (F=310), computed in a fixed order mirrored exactly in infer.c (all double, sequential sums):
x (64 z-ish samples), d (63 diffs), |d| (63), |residual vs 5-pt moving average| (64),
8 segment means/stds/slopes, 7 |segment-mean jumps|, mean, std, max|d|, max|r|,
2 zero-crossing counts, 3 threshold counts, lag1..8 autocorr, |half1-half2| lag1..8 autocorr.
Weights: int32 magic 0x414E5331, F, C, 0; float32 Ws[F][C] (standardization folded in), bf[C]."""
import json, math, struct, sys

import numpy as np

F = 310
SEED, LR, L2, BATCH, EPOCHS = 7, 0.02, 1e-4, 64, 60


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(bl):
    x = [(bl[i] - 127.5) / 64.0 for i in range(64)]
    d = [x[i + 1] - x[i] for i in range(63)]
    ad = [abs(v) for v in d]
    m = [0.0] * 64
    for i in range(64):
        lo = i - 2 if i >= 2 else 0
        hi = i + 2 if i <= 61 else 63
        s = 0.0
        for j in range(lo, hi + 1):
            s += x[j]
        m[i] = s / (hi - lo + 1)
    r = [abs(x[i] - m[i]) for i in range(64)]
    f = [0.0] * F
    f[0:64] = x
    f[64:127] = d
    f[127:190] = ad
    f[190:254] = r
    segmean, segstd, segslope = [0.0] * 8, [0.0] * 8, [0.0] * 8
    for s8 in range(8):
        sm = 0.0
        for i in range(8 * s8, 8 * s8 + 8):
            sm += x[i]
        sm /= 8.0
        ss = 0.0
        for i in range(8 * s8, 8 * s8 + 8):
            dv = x[i] - sm
            ss += dv * dv
        num, t = 0.0, -3.5
        for i in range(8 * s8, 8 * s8 + 8):
            num += t * x[i]
            t += 1.0
        segmean[s8], segstd[s8], segslope[s8] = sm, math.sqrt(ss / 8.0), num / 42.0
    f[254:262] = segmean
    f[262:270] = segstd
    f[270:278] = segslope
    for i in range(1, 8):
        f[277 + i] = abs(segmean[i] - segmean[i - 1])
    sx = 0.0
    for v in x:
        sx += v
    meanx = sx / 64.0
    ssx = 0.0
    for v in x:
        dv = v - meanx
        ssx += dv * dv
    maxd = 0.0
    for v in ad:
        if v > maxd:
            maxd = v
    maxr = 0.0
    for v in r:
        if v > maxr:
            maxr = v
    zc1 = 0.0
    for i in range(63):
        if (x[i] - meanx) * (x[i + 1] - meanx) < 0.0:
            zc1 += 1.0
    zc2 = 0.0
    for i in range(62):
        if d[i] * d[i + 1] < 0.0:
            zc2 += 1.0
    mad = 0.0
    for v in ad:
        mad += v
    mad /= 63.0
    mr = 0.0
    for v in r:
        mr += v
    mr /= 64.0
    cd1 = cd2 = cr = 0.0
    for v in ad:
        if v > 6.0 * mad:
            cd1 += 1.0
        if v > 12.0 * mad:
            cd2 += 1.0
    for v in r:
        if v > 3.0 * mr:
            cr += 1.0
    f[285], f[286], f[287], f[288] = meanx, math.sqrt(ssx / 64.0), maxd, maxr
    f[289], f[290], f[291], f[292], f[293] = zc1, zc2, cd1, cd2, cr
    den = 0.0
    for v in x:
        den += v * v
    for L in range(1, 9):
        num = 0.0
        for i in range(0, 64 - L):
            num += x[i] * x[i + L]
        f[293 + L] = num / (den + 1e-9)
    ahs = []
    for h in range(2):
        off = 32 * h
        den2 = 0.0
        for i in range(off, off + 32):
            den2 += x[i] * x[i]
        for L in range(1, 9):
            num = 0.0
            for i in range(off, off + 32 - L):
                num += x[i] * x[i + L]
            ahs.append(num / (den2 + 1e-9))
    for L in range(8):
        f[302 + L] = abs(ahs[L] - ahs[8 + L])
    return f


def main():
    json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    X = np.array([features(list(rec)) for rec in recs], dtype=np.float64)
    n = X.shape[0]
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Z = ((X - mu) / sd).astype(np.float64)
    rng = np.random.default_rng(SEED)
    W = np.zeros((F, C), np.float64)
    b = np.zeros(C, np.float64)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    Y = np.zeros((n, C), np.float64)
    Y[np.arange(n), y] = 1.0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            zb, yb = Z[idx], Y[idx]
            S = zb @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            G = (P - yb) / len(idx)
            gW = zb.T @ G + L2 * W
            gb = G.sum(axis=0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    Ws = (W / sd[:, None]).astype(np.float64)
    bf = b - (Ws * mu[:, None]).sum(axis=0)
    out = struct.pack("<4i", 0x414E5331, F, C, 0)
    out += Ws.astype("<f4").tobytes() + bf.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anostat inference: ./infer weights.bin in.rec N
 * Recomputes the same 310 double features as train.py (identical operation order),
 * then scores with folded standardized linear weights. Output: one byte per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 310
#define MAGIC 0x414E5331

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

static void features(const unsigned char *bb, double *f) {
    double x[64], d[63], ad[63], m[64], r[64];
    for (int i = 0; i < 64; i++) x[i] = ((double)bb[i] - 127.5) / 64.0;
    for (int i = 0; i < 63; i++) { d[i] = x[i + 1] - x[i]; ad[i] = fabs(d[i]); }
    for (int i = 0; i < 64; i++) {
        int lo = i >= 2 ? i - 2 : 0, hi = i <= 61 ? i + 2 : 63;
        double s = 0.0;
        for (int j = lo; j <= hi; j++) s += x[j];
        m[i] = s / (double)(hi - lo + 1);
    }
    for (int i = 0; i < 64; i++) r[i] = fabs(x[i] - m[i]);
    for (int i = 0; i < 64; i++) f[i] = x[i];
    for (int i = 0; i < 63; i++) { f[64 + i] = d[i]; f[127 + i] = ad[i]; }
    for (int i = 0; i < 64; i++) f[190 + i] = r[i];
    double segmean[8], segstd[8], segslope[8];
    for (int s8 = 0; s8 < 8; s8++) {
        double sm = 0.0;
        for (int i = 8 * s8; i < 8 * s8 + 8; i++) sm += x[i];
        sm /= 8.0;
        double ss = 0.0;
        for (int i = 8 * s8; i < 8 * s8 + 8; i++) { double dv = x[i] - sm; ss += dv * dv; }
        double num = 0.0, t = -3.5;
        for (int i = 8 * s8; i < 8 * s8 + 8; i++) { num += t * x[i]; t += 1.0; }
        segmean[s8] = sm; segstd[s8] = sqrt(ss / 8.0); segslope[s8] = num / 42.0;
    }
    for (int i = 0; i < 8; i++) { f[254 + i] = segmean[i]; f[262 + i] = segstd[i]; f[270 + i] = segslope[i]; }
    for (int i = 1; i < 8; i++) f[277 + i] = fabs(segmean[i] - segmean[i - 1]);
    double sx = 0.0;
    for (int i = 0; i < 64; i++) sx += x[i];
    double meanx = sx / 64.0, ssx = 0.0;
    for (int i = 0; i < 64; i++) { double dv = x[i] - meanx; ssx += dv * dv; }
    f[285] = meanx; f[286] = sqrt(ssx / 64.0);
    double maxd = 0.0;
    for (int i = 0; i < 63; i++) if (ad[i] > maxd) maxd = ad[i];
    double maxr = 0.0;
    for (int i = 0; i < 64; i++) if (r[i] > maxr) maxr = r[i];
    f[287] = maxd; f[288] = maxr;
    double zc1 = 0.0;
    for (int i = 0; i < 63; i++) if ((x[i] - meanx) * (x[i + 1] - meanx) < 0.0) zc1 += 1.0;
    double zc2 = 0.0;
    for (int i = 0; i < 62; i++) if (d[i] * d[i + 1] < 0.0) zc2 += 1.0;
    f[289] = zc1; f[290] = zc2;
    double mad = 0.0;
    for (int i = 0; i < 63; i++) mad += ad[i];
    mad /= 63.0;
    double mr = 0.0;
    for (int i = 0; i < 64; i++) mr += r[i];
    mr /= 64.0;
    double cd1 = 0.0, cd2 = 0.0;
    for (int i = 0; i < 63; i++) {
        if (ad[i] > 6.0 * mad) cd1 += 1.0;
        if (ad[i] > 12.0 * mad) cd2 += 1.0;
    }
    double cr = 0.0;
    for (int i = 0; i < 64; i++) if (r[i] > 3.0 * mr) cr += 1.0;
    f[291] = cd1; f[292] = cd2; f[293] = cr;
    double den = 0.0;
    for (int i = 0; i < 64; i++) den += x[i] * x[i];
    for (int L = 1; L <= 8; L++) {
        double num = 0.0;
        for (int i = 0; i < 64 - L; i++) num += x[i] * x[i + L];
        f[293 + L] = num / (den + 1e-9);
    }
    double ah0[9], ah1[9];
    for (int h = 0; h < 2; h++) {
        int off = 32 * h;
        double den2 = 0.0;
        for (int i = off; i < off + 32; i++) den2 += x[i] * x[i];
        for (int L = 1; L <= 8; L++) {
            double num = 0.0;
            for (int i = off; i < off + 32 - L; i++) num += x[i] * x[i + L];
            double v = num / (den2 + 1e-9);
            if (h == 0) ah0[L] = v; else ah1[L] = v;
        }
    }
    for (int L = 1; L <= 8; L++) f[301 + L] = fabs(ah0[L] - ah1[L]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t fF = hd[1], C = hd[2];
    if (fF != F || C != 2 || nw != 16 + 4L * ((long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *Wf = (const float *)(hd + 4);
    const float *bf = Wf + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[F], s[2];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, f);
        s[0] = (double)bf[0]; s[1] = (double)bf[1];
        for (int j = 0; j < F; j++) {
            double w0 = (double)Wf[(long)j * 2], w1 = (double)Wf[(long)j * 2 + 1];
            s[0] += f[j] * w0;
            s[1] += f[j] * w1;
        }
        unsigned char best = s[1] > s[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```