```hypothesis
Family: anomaly-feat — hand-crafted signal-statistics features (level, spread, first/second derivatives,
least-squares trend residual, median-filter residual, CUSUM split statistic, band-energy fractions of a
DFT of the raw window and of the differenced window) fed to a plain multinomial logistic regression.
Why: the three anomaly types (spike, level shift, frequency change) are each nearly linearly separable in
dedicated statistics — spike → median residual / zmax, shift → CUSUM / half-diff, frequency change →
DFT band-energy ratios — whereas label-linear must discover these from 64 raw byte tables and competes on
the unhelpful absolute phase of random sinusoids. Small feature count (26) also makes inference far
cheaper than the 64x256 table lookups of label-linear.
Result showing it does not: dev accuracy at or below label-linear's (≈ majority + a few points) despite
the engineered features, or matching accuracy at higher ns/item.
```

```python
"""anomaly-feat: engineered signal features + multinomial logistic regression for fixed-size byte
windows (anomaly task).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, single thread)
Features (26, in order): mean; std; zmax; d1 mean/std/max/min; d2 std/maxabs; trend-residual std/maxabs;
median-filter(5) residual std/maxabs; CUSUM max split diff; half-window mean diff; count(|z|>3);
log DFT energy and 4 band-energy fractions (raw, differenced). Standardized by train stats; Adam
full-batch, L2. Weights: int32 magic 0x46454131, F, C, 0; float32 mu[F], sd[F], W[F*C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x46454131
LR, ITERS, L2 = 0.05, 3000, 1e-3


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def medfilt5(x):
    L = x.shape[1]
    pad = np.concatenate([np.repeat(x[:, :1], 2, 1), x, np.repeat(x[:, -1:], 2, 1)], axis=1)
    w = np.lib.stride_tricks.sliding_window_view(pad, 5, axis=1)
    return np.median(w, axis=2)


def cusum(x):
    L = x.shape[1]
    c = np.cumsum(x, axis=1)
    s = np.arange(1, L)
    mL = c[:, :-1] / s
    mR = (c[:, -1:] - c[:, :-1]) / (L - s)
    return np.abs(mL - mR).max(1)


def dft_feats(x):
    L = x.shape[1]
    K = L // 2
    xm = x - x.mean(1, keepdims=True)
    ang = 2 * np.pi * np.outer(np.arange(1, K + 1), np.arange(L)) / L
    re = np.cos(ang) @ xm.T
    im = -np.sin(ang) @ xm.T
    p = re * re + im * im
    tot = p.sum(0)
    c1 = max(1, int(K * 0.08)); c2 = int(K * 0.2); c3 = int(K * 0.4)
    fr = [p[0:c1].sum(0), p[c1:c2].sum(0), p[c2:c3].sum(0), p[c3:K].sum(0)]
    return np.log(tot + 1e-9), np.stack(fr, 1) / tot


def features(X):
    x = X.astype(np.float64)
    L = x.shape[1]
    mean = x.mean(1)
    xc = x - mean[:, None]
    std = np.sqrt((xc * xc).mean(1))
    s_safe = np.maximum(std, 1e-9)
    zmax = np.abs(xc).max(1) / s_safe
    d1 = np.diff(x, axis=1)
    d2 = np.diff(d1, axis=1)
    i = np.arange(L, dtype=np.float64)
    slope = (xc * i).sum(1) / (i * i).sum()
    res = xc - slope[:, None] * i
    mr = x - medfilt5(x)
    half = x[:, :L // 2].mean(1) - x[:, L // 2:].mean(1)
    c3 = (np.abs(xc) > 3 * s_safe).sum(1).astype(np.float64)
    lt, fb = dft_feats(x)
    lt1, fb1 = dft_feats(d1)
    return np.column_stack([
        mean, std, zmax,
        d1.mean(1), d1.std(1), d1.max(1), d1.min(1),
        d2.std(1), np.abs(d2).max(1),
        res.std(1), np.abs(res).max(1),
        mr.std(1), np.abs(mr).max(1),
        cusum(x), half, c3,
        lt, fb[:, 0], fb[:, 1], fb[:, 2], fb[:, 3],
        lt1, fb1[:, 0], fb1[:, 1], fb1[:, 2], fb1[:, 3],
    ])


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X[:1]).shape[1]
    Fe = features(X)
    mu = Fe.mean(0)
    sd = Fe.std(0)
    sd[sd == 0] = 1.0
    Z = (Fe - mu) / sd
    n = Z.shape[0]
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((F, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, ITERS + 1):
        S = Z @ W + b
        S -= S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, F, C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anomaly-feat: engineered features + linear classifier. ./infer weights.bin in.rec N
 * Input records are fixed-size byte windows; output is one byte, the argmax class (first max wins).
 * Weights: int32 magic 0x46454131, F, C, 0; float32 mu[F], sd[F], W[F*C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXL 4096
static const double PI = 3.14159265358979323846;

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

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void band_powers(const double *xm, int L, double *logtot, double *frac) {
    int K = L / 2;
    int c1 = (int)(K * 0.08); if (c1 < 1) c1 = 1;
    int c2 = (int)(K * 0.2), c3 = (int)(K * 0.4);
    double tot = 0, p[4] = {0, 0, 0, 0};
    for (int k = 1; k <= K; k++) {
        double re = 0, im = 0;
        for (int n = 0; n < L; n++) {
            double a = 2 * PI * k * n / L;
            re += xm[n] * cos(a); im -= xm[n] * sin(a);
        }
        double pw = re * re + im * im;
        tot += pw;
        if (k <= c1) p[0] += pw;
        else if (k <= c2) p[1] += pw;
        else if (k <= c3) p[2] += pw;
        else p[3] += pw;
    }
    *logtot = log(tot + 1e-9);
    for (int b = 0; b < 4; b++) frac[b] = p[b] / tot;
}

static void features(const double *x, int L, double *f) {
    static double xc[MAXL], d1[MAXL], d2[MAXL], res[MAXL], cen[MAXL], w[5];
    double mean = 0;
    for (int i = 0; i < L; i++) mean += x[i];
    mean /= L;
    double ss = 0, amax = 0;
    for (int i = 0; i < L; i++) {
        xc[i] = x[i] - mean; ss += xc[i] * xc[i];
        if (fabs(xc[i]) > amax) amax = fabs(xc[i]);
    }
    double std = sqrt(ss / L), s_safe = std > 1e-9 ? std : 1e-9;
    f[0] = mean; f[1] = std; f[2] = amax / s_safe;
    int L1 = L - 1;
    double dm = 0, dmin = 1e300, dmax = -1e300;
    for (int i = 0; i < L1; i++) {
        d1[i] = x[i + 1] - x[i]; dm += d1[i];
        if (d1[i] < dmin) dmin = d1[i];
        if (d1[i] > dmax) dmax = d1[i];
    }
    dm /= L1;
    double dv = 0;
    for (int i = 0; i < L1; i++) dv += (d1[i] - dm) * (d1[i] - dm);
    f[3] = dm; f[4] = sqrt(dv / L1); f[5] = dmax; f[6] = dmin;
    int L2n = L1 - 1;
    double d2m = 0, d2v = 0, d2a = 0;
    for (int i = 0; i < L2n; i++) { d2[i] = d1[i + 1] - d1[i]; d2m += d2[i]; }
    d2m /= L2n;
    for (int i = 0; i < L2n; i++) {
        d2v += (d2[i] - d2m) * (d2[i] - d2m);
        if (fabs(d2[i]) > d2a) d2a = fabs(d2[i]);
    }
    f[7] = sqrt(d2v / L2n); f[8] = d2a;
    double num = 0, den = 0;
    for (int i = 0; i < L; i++) { num += (double)i * xc[i]; den += (double)i * i; }
    double slope = num / den, rs = 0, ra = 0;
    for (int i = 0; i < L; i++) {
        res[i] = xc[i] - slope * i; rs += res[i] * res[i];
        if (fabs(res[i]) > ra) ra = fabs(res[i]);
    }
    f[9] = sqrt(rs / L); f[10] = ra;
    double ms = 0, ma = 0;
    for (int j = 0; j < L; j++) {
        for (int t = 0; t < 5; t++) {
            int idx = j + t - 2;
            if (idx < 0) idx = 0;
            if (idx > L - 1) idx = L - 1;
            w[t] = x[idx];
        }
        qsort(w, 5, sizeof(double), cmp_d);
        double r = x[j] - w[2]; ms += r * r;
        if (fabs(r) > ma) ma = fabs(r);
    }
    f[11] = sqrt(ms / L); f[12] = ma;
    double total = mean * L, run = 0, best = 0;
    for (int s = 0; s < L - 1; s++) {
        run += x[s];
        double d = fabs(run / (s + 1) - (total - run) / (L - s - 1));
        if (d > best) best = d;
    }
    f[13] = best;
    double a = 0, b = 0;
    for (int i = 0; i < L / 2; i++) a += x[i];
    for (int i = L / 2; i < L; i++) b += x[i];
    f[14] = a / (L / 2) - b / (L - L / 2);
    int c3 = 0;
    for (int i = 0; i < L; i++) if (fabs(xc[i]) > 3 * s_safe) c3++;
    f[15] = (double)c3;
    double frac[4];
    band_powers(xc, L, &f[16], frac);
    f[17] = frac[0]; f[18] = frac[1]; f[19] = frac[2]; f[20] = frac[3];
    for (int i = 0; i < L1; i++) cen[i] = d1[i] - dm;
    band_powers(cen, L1, &f[21], frac);
    f[22] = frac[0]; f[23] = frac[1]; f[24] = frac[2]; f[25] = frac[3];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46454131) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F < 1 || F > 4096 || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)F * 2 + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F, *W = sd + F, *bb = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *xs = malloc(sizeof(double) * MAXL);
    double *ft = malloc(sizeof(double) * (F > 26 ? F : 26));
    float *sc = malloc(sizeof(float) * C);
    int L = -1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < 16 || k > MAXL) { fprintf(stderr, "item %ld bad length %u\n", i, k); return 3; }
        if (L < 0) L = (int)k;
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }
        for (int j = 0; j < L; j++) xs[j] = (double)xi[j];
        features(xs, L, ft);
        for (int c = 0; c < C; c++) {
            double s = bb[c];
            for (int j = 0; j < F; j++)
                s += (double)W[(long)j * C + c] * (ft[j] - (double)mu[j]) / (double)sd[j];
            sc[c] = (float)s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```