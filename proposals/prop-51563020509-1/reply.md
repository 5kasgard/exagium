```hypothesis
Family: label-featlog — robust hand-crafted time-series features (spike/step/spectral statistics of the
decoded 64-sample window) fed to a multinomial logistic head, exported as a weights file the C infer
recomputes features from. Why: the anomalies are defined by point spikes (±8 sd), level shifts (+6 sd)
and frequency changes, none of which a per-byte linear table can see directly; features like max residual
from a 3-tap smooth, max sliding 8-vs-8 window step, max |v - median|, detrended residual std and a
half-window lag-1-autocorrelation / zero-crossing difference target each anomaly type almost analytically,
so a tiny linear head should beat label-linear's raw byte table while inference stays O(d) per item.
Falsifying result: if dev accuracy of label-featlog is ≤ label-linear's dev accuracy, the features are
not capturing the injected anomalies (most likely the frequency-change class) and the family should be
dropped.
```

```python
"""label-featlog: hand-crafted anomaly features + logistic head for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features (float64, computed identically in infer.c): window mean/std/min/max, first/second difference
max/mean/std, max deviation from median, max/std of residual from a 3-tap smooth, least-squares slope,
detrended residual std, half-mean difference, max |8-window mean step|, zero-crossing counts per half and
total, lag-1 autocorrelation difference between halves. Standardized with train stats; L2 logistic via
full-batch Adam. Weights: int32 magic 0x46454C31, F, C; float32 mu[F], isd[F], W[F*C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC, EPOCHS, LR, L2 = 0x46454C31, 400, 0.1, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(V):
    n, d = V.shape
    d1 = np.diff(V, axis=1)
    d2 = np.diff(V, 2, axis=1)
    ad1, ad2 = np.abs(d1), np.abs(d2)
    med = np.median(V, axis=1)
    sm = (V[:, :-2] + V[:, 1:-1] + V[:, 2:]) / 3.0
    res = V[:, 1:-1] - sm
    t = np.arange(d, dtype=np.float64) - (d - 1) / 2.0
    slope = (V * t).sum(1) / (t * t).sum()
    resid = V - slope[:, None] * t
    h1 = V[:, :d // 2].mean(1)
    h2 = V[:, d // 2:].mean(1)
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(V, axis=1)], axis=1)
    w8 = (cs[:, 8:] - cs[:, :-8]) / 8.0
    step = np.abs(w8[:, 8:] - w8[:, :-8]).max(1)
    A, B = d1[:, :d // 2], d1[:, -(d // 2):]
    zcA = (A[:, 1:] * A[:, :-1] < 0).sum(1).astype(np.float64)
    zcB = (B[:, 1:] * B[:, :-1] < 0).sum(1).astype(np.float64)
    zcT = (d1[:, 1:] * d1[:, :-1] < 0).sum(1).astype(np.float64)

    def ac(x):
        m = x.mean(1, keepdims=True)
        xc = x - m
        return (xc[:, :-1] * xc[:, 1:]).sum(1) / ((xc * xc).sum(1) + 1e-12)

    cols = [V.mean(1), V.std(1), V.min(1), V.max(1),
            ad1.max(1), ad1.mean(1), d1.std(1),
            ad2.max(1), ad2.mean(1),
            np.abs(V - med[:, None]).max(1),
            np.abs(res).max(1), res.std(1),
            slope, resid.std(1),
            h2 - h1, step,
            zcB - zcA, zcT,
            ac(V[:, :d // 2]) - ac(V[:, d // 2:])]
    return np.stack(cols, axis=1)


def main():
    json.load(open(sys.argv[1]))
    d = 64  # fixed by card; validated below
    recs = records(sys.argv[2])
    d = len(recs[0])
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = json.load(open(sys.argv[1]))["classes"]
    V = X / 255.0 * 8.0 - 4.0
    F = features(V).shape[1]
    Ftr = features(V)
    mu = Ftr.mean(0)
    sd = Ftr.std(0)
    isd = 1.0 / np.where(sd < 1e-9, 1.0, sd)
    Z = (Ftr - mu) * isd
    n = len(y)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((F, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, EPOCHS + 1):
        S = Z @ W + b
        S -= S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW
        vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, F, C)
    out += mu.astype("<f4").tobytes() + isd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog infer: ./infer weights.bin in.rec N
 * Recomputes the same 19 features as train.py (double precision), standardizes with stored
 * mu/isd, scores with a linear head, outputs the argmax class byte per record.
 * Weights: int32 magic 0x46454C31, F, C; float32 mu[F], isd[F], W[F*C], b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 4096
#define MAGIC 0x46454C31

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

static double mean(const double *v, int a, int b) {
    double s = 0; for (int i = a; i < b; i++) s += v[i];
    return s / (b - a);
}

static double ac(const double *v, int a, int b) {
    double m = mean(v, a, b), num = 0, den = 0;
    for (int i = a; i < b; i++) { double x = v[i] - m; num += x * (i + 1 < b ? v[i + 1] - m : 0.0); den += x * x; }
    return num / (den + 1e-12);
}

static void features(const unsigned char *xb, int d, double *f) {
    double v[MAXD];
    for (int i = 0; i < d; i++) v[i] = xb[i] / 255.0 * 8.0 - 4.0;
    /* copy for scratch */
    double w[MAXD];
    for (int i = 0; i < d; i++) w[i] = v[i];
    /* f0 mean, f1 std, f2 min, f3 max */
    double m = 0, mn = v[0], mx = v[0];
    for (int i = 0; i < d; i++) { m += v[i]; if (v[i] < mn) mn = v[i]; if (v[i] > mx) mx = v[i]; }
    m /= d;
    double var = 0;
    for (int i = 0; i < d; i++) var += (v[i] - m) * (v[i] - m);
    f[0] = m; f[1] = sqrt(var / d); f[2] = mn; f[3] = mx;
    /* differences */
    double maxad1 = 0, sumad1 = 0, var1 = 0, m1 = 0, maxad2 = 0, sumad2 = 0;
    double d1[MAXD], d2[MAXD];
    for (int i = 0; i < d - 1; i++) { d1[i] = v[i + 1] - v[i]; m1 += d1[i]; }
    m1 /= (d - 1);
    for (int i = 0; i < d - 1; i++) {
        double a = fabs(d1[i]); if (a > maxad1) maxad1 = a; sumad1 += a; var1 += (d1[i] - m1) * (d1[i] - m1);
    }
    for (int i = 0; i < d - 2; i++) { d2[i] = d1[i + 1] - d1[i]; double a = fabs(d2[i]); if (a > maxad2) maxad2 = a; sumad2 += a; }
    f[4] = maxad1; f[5] = sumad1 / (d - 1); f[6] = sqrt(var1 / (d - 1));
    f[7] = maxad2; f[8] = sumad2 / (d - 2 > 0 ? d - 2 : 1);
    /* median */
    for (int i = 1; i < d; i++) { double key = w[i]; int j = i - 1; while (j >= 0 && w[j] > key) { w[j + 1] = w[j]; j--; } w[j + 1] = key; }
    double med = d % 2 ? w[d / 2] : 0.5 * (w[d / 2 - 1] + w[d / 2]);
    double dev = 0;
    for (int i = 0; i < d; i++) { double a = fabs(v[i] - med); if (a > dev) dev = a; }
    f[9] = dev;
    /* 3-tap smooth residual */
    double maxres = 0, rvar = 0, rm = 0;
    int nr = d - 2;
    double rs[MAXD];
    for (int i = 0; i < nr; i++) { rs[i] = v[i + 1] - (v[i] + v[i + 1] + v[i + 2]) / 3.0; rm += rs[i]; }
    rm /= nr;
    for (int i = 0; i < nr; i++) { double a = fabs(rs[i]); if (a > maxres) maxres = a; rvar += (rs[i] - rm) * (rs[i] - rm); }
    f[10] = maxres; f[11] = sqrt(rvar / nr);
    /* slope and detrended residual std */
    double tsum = 0, vt = 0;
    double tc = (d - 1) / 2.0;
    for (int i = 0; i < d; i++) { double t = i - tc; tsum += t * t; vt += v[i] * t; }
    double slope = vt / tsum;
    double rv = 0;
    for (int i = 0; i < d; i++) { double r = v[i] - slope * (i - tc); rv += r * r; }
    f[12] = slope; f[13] = sqrt(rv / d);
    /* half means */
    f[14] = mean(v, d / 2, d) - mean(v, 0, d / 2);
    /* sliding 8-window step */
    double cs[MAXD + 1];
    cs[0] = 0;
    for (int i = 0; i < d; i++) cs[i + 1] = cs[i] + v[i];
    double maxstep = 0;
    for (int i = 0; i + 16 <= d; i++) {
        double a = (cs[i + 8] - cs[i]) / 8.0, b = (cs[i + 16] - cs[i + 8]) / 8.0;
        double s = fabs(b - a); if (s > maxstep) maxstep = s;
    }
    f[15] = maxstep;
    /* zero crossings of d1 in halves and total */
    int h = d / 2;
    int zcA = 0, zcB = 0, zcT = 0;
    for (int i = 0; i < d - 2; i++) if (d1[i] * d1[i + 1] < 0) zcT++;
    for (int i = 0; i + 1 < h; i++) if (d1[i] * d1[i + 1] < 0) zcA++;
    for (int i = d - 1 - h; i + 1 < d - 1; i++) if (d1[i] * d1[i + 1] < 0) zcB++;
    f[16] = (double)zcB - (double)zcA;
    f[17] = (double)zcT;
    /* lag-1 autocorrelation difference of halves */
    f[18] = ac(v, 0, h) - ac(v, h, d);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F < 1 || F > 4096 || C < 1 || C > 256 || nw != 12 + 4L * ((long)F * 2 + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 3), *isd = mu + F;
    const float *W = isd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[4096];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k < 3 || (int)k > MAXD) { fprintf(stderr, "item %ld bad length %u\n", i, k); return 3; }
        features(xi, (int)k, f);
        int best = 0;
        double bests = -1e300;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++) s += (double)W[(long)j * C + c] * ((f[j] - (double)mu[j]) * (double)isd[j]);
            if (s > bests) { bests = s; best = c; }
        }
        unsigned char ob = (unsigned char)best;
        put_rec(stdout, &ob, 1);
    }
    return 0;
}
```