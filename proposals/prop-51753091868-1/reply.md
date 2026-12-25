```hypothesis
Family: label-resfeat — a "residual statistics" family. Instead of learning from raw bytes, it extracts
deterministic signal-processing features per 64-sample window: dominant-frequency periodogram fraction,
second-peak ratio, lag-1 autocorrelation, max first/second difference in sd units, max 4-sample running
mean deviation (level shift), and residuals from a least-squares fit of [1, t, cos, sin] at the dominant
frequency (max |resid|, mean |resid|, max |running sum of resid|). A single logistic regression over these
~10 standardized features is trained with deterministic full-batch Adam and class-balanced weights.
Why it should do well: all three injected anomaly types (spike, level shift, frequency change) produce
extreme values in these shape/spectral features, while a clean noisy sinusoid does not; a linear model on
raw z-scored bytes (label-linear) must learn sinusoid structure from scratch, which costs capacity and
data. Cost per item is ~one periodogram scan + a 4x4 solve, far cheaper than any learned table lookup.
Falsification: if dev accuracy of this family is at or below label-linear's dev accuracy, the residual
features do not separate the anomaly types and the family fails.
```

```python
"""label-resfeat: residual-statistics features + logistic regression for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features per window (double precision): mean, sd, max|d1|/sd, max|d2|/sd, max|run-mean4 - mean|/sd,
lag-1 autocorr, dominant periodogram fraction, second-peak/top ratio, max|resid|/sd, mean|resid|/sd,
max|cumsum resid|/(8*sd) from a LS fit of [1, t/32, cos(w t), sin(w t)] at the dominant frequency.
Weights format: int32 magic 0x52465331, d, F, 0; float32 mu[F], sd[F], W[F], b."""
import json, struct, sys

import numpy as np

F = 10
MAGIC = 0x52465331
STEPS, LR, L2 = 2000, 0.05, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n, d) uint8 -> decoded floats
    x = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, d = x.shape
    t = np.arange(d, dtype=np.float64)
    ks = np.arange(1, d // 2, dtype=np.float64)          # 1..31 cycles
    ang = 2.0 * np.pi * np.outer(ks, t) / d              # (K, d)
    cs, sn = np.cos(ang), np.sin(ang)
    xc = x - x.mean(axis=1, keepdims=True)
    pk = (xc @ cs.T) ** 2 + (xc @ sn.T) ** 2             # (n, K)
    top = pk.argmax(axis=1)
    psum = pk.sum(axis=1) + 1e-300
    r1 = pk[np.arange(n), top] / psum
    pk2 = pk.copy()
    for i in range(n):                                    # exclude neighbours of the peak
        pk2[i, max(0, top[i] - 1):top[i] + 2] = 0.0
    r2 = pk2.max(axis=1) / (pk[np.arange(n), top] + 1e-300)
    w = ks[top]                                           # cycles per window
    feats = np.empty((n, F))
    for i in range(n):
        v = x[i]
        m = v.mean()
        s = max(v.std(), 1e-6)
        d1 = np.diff(v)
        d2 = np.diff(d1)
        rm = np.convolve(v, np.ones(4) / 4.0, mode="valid")
        ac1 = np.sum((v[:-1] - m) * (v[1:] - m)) / (d * s * s)
        om = 2.0 * np.pi * w[i] / d
        A = np.stack([np.ones(d), t / 32.0, np.cos(om * t), np.sin(om * t)], axis=1)
        coef, *_ = np.linalg.lstsq(A, v, rcond=None)
        res = v - A @ coef
        csum = np.cumsum(res)
        feats[i] = [m, s, np.abs(d1).max() / s, np.abs(d2).max() / s,
                    np.abs(rm - m).max() / s, ac1, r1[i], r2[i],
                    np.abs(res).max() / s, np.abs(res).mean() / s,
                    ]
        feats[i, 9] = np.abs(csum).max() / (8.0 * s)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Fv = features(X)
    mu = Fv.mean(axis=0)
    sd = Fv.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = (Fv - mu) / sd
    n = len(y)
    np_pos = max((y == 1).sum(), 1)
    np_neg = max((y == 0).sum(), 1)
    wgt = np.where(y == 1, n / (2.0 * np_pos), n / (2.0 * np_neg))
    w = np.zeros(F)
    b = 0.0
    mw = np.zeros(F)
    vw = np.zeros(F)
    mb = vb = 0.0
    for step in range(1, STEPS + 1):
        z = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-z))
        g = (p - y) * wgt
        gw = Z.T @ g / n + L2 * w
        gb = g.sum() / n
        mw = 0.9 * mw + 0.1 * gw
        vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** step)) / (np.sqrt(vw / (1 - 0.999 ** step)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** step)) / (np.sqrt(vb / (1 - 0.999 ** step)) + 1e-8)
    d = card["input"]["bytes"]
    out = struct.pack("<4i", MAGIC, d, F, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resfeat: ./infer weights.bin in.rec N
 * Computes the same residual-statistics features as train.py (double precision), z-scores them with the
 * stored mu/sd, applies a linear logistic score, and emits one byte per record (1 = anomaly).
 * Weights: int32 magic 0x52465331, d, F, 0; float32 mu[F], sd[F], W[F], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 4096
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
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

/* solve the 4x4 normal-equation system G c = rhs by Gaussian elimination with partial pivoting */
static void solve4(double G[4][4], double rhs[4], double c[4]) {
    for (int col = 0; col < 4; col++) {
        int piv = col;
        for (int r = col + 1; r < 4; r++) if (fabs(G[r][col]) > fabs(G[piv][col])) piv = r;
        if (piv != col) {
            for (int j = 0; j < 4; j++) { double t = G[col][j]; G[col][j] = G[piv][j]; G[piv][j] = t; }
            double t = rhs[col]; rhs[col] = rhs[piv]; rhs[piv] = t;
        }
        if (fabs(G[col][col]) < 1e-12) G[col][col] = 1e-12;
        for (int r = col + 1; r < 4; r++) {
            double f = G[r][col] / G[col][col];
            for (int j = col; j < 4; j++) G[r][j] -= f * G[col][j];
            rhs[r] -= f * rhs[col];
        }
    }
    for (int r = 3; r >= 0; r--) {
        double s = rhs[r];
        for (int j = r + 1; j < 4; j++) s -= G[r][j] * c[j];
        c[r] = s / G[r][r];
    }
}

static void features(const unsigned char *b, int d, double *ft) {
    double x[MAXD];
    double m = 0.0;
    for (int i = 0; i < d; i++) { x[i] = b[i] / 255.0 * 8.0 - 4.0; m += x[i]; }
    m /= d;
    double v2 = 0.0;
    for (int i = 0; i < d; i++) { double e = x[i] - m; v2 += e * e; }
    double sd = sqrt(v2 / d);
    if (sd < 1e-6) sd = 1e-6;
    double d1max = 0.0, d2max = 0.0;
    for (int i = 1; i < d; i++) {
        double a = fabs(x[i] - x[i - 1]);
        if (a > d1max) d1max = a;
        if (i >= 2) { a = fabs(x[i] - 2.0 * x[i - 1] + x[i - 2]); if (a > d2max) d2max = a; }
    }
    double rmmax = 0.0;
    for (int i = 3; i < d; i++) {
        double rm = (x[i] + x[i - 1] + x[i - 2] + x[i - 3]) / 4.0;
        double a = fabs(rm - m);
        if (a > rmmax) rmmax = a;
    }
    double ac1 = 0.0;
    for (int i = 0; i + 1 < d; i++) ac1 += (x[i] - m) * (x[i + 1] - m);
    ac1 /= (double)d * sd * sd;
    /* periodogram over integer frequencies 1..d/2-1, mean removed */
    int K = d / 2 - 1;
    int KMAX = MAXD / 2;
    if (K > KMAX) K = KMAX;
    double *pk = malloc(sizeof(double) * (K > 0 ? K : 1));
    double psum = 0.0, pbest = -1.0; int top = 0;
    for (int k = 1; k <= K; k++) {
        double cr = 0.0, ci = 0.0;
        for (int i = 0; i < d; i++) {
            double ang = 2.0 * M_PI * (double)k * (double)i / (double)d;
            double e = x[i] - m;
            cr += e * cos(ang); ci += e * sin(ang);
        }
        pk[k - 1] = cr * cr + ci * ci;
        psum += pk[k - 1];
        if (pk[k - 1] > pbest) { pbest = pk[k - 1]; top = k; }
    }
    if (psum < 1e-300) psum = 1e-300;
    double r1 = pbest / psum;
    double p2 = 0.0;
    for (int k = 1; k <= K; k++) {
        if (k >= top - 1 && k <= top + 1) continue;
        if (pk[k - 1] > p2) p2 = pk[k - 1];
    }
    double r2 = p2 / (pbest + 1e-300);
    free(pk);
    /* least-squares fit of [1, t/32, cos(w t), sin(w t)] via normal equations */
    double om = 2.0 * M_PI * (double)top / (double)d;
    double G[4][4] = {{0}}, rhs[4] = {0}, coef[4] = {0};
    for (int i = 0; i < d; i++) {
        double bas[4] = {1.0, (double)i / 32.0, cos(om * (double)i), sin(om * (double)i)};
        for (int a = 0; a < 4; a++) {
            rhs[a] += bas[a] * x[i];
            for (int c = 0; c < 4; c++) G[a][c] += bas[a] * bas[c];
        }
    }
    solve4(G, rhs, coef);
    double resmax = 0.0, ressum = 0.0, cummax = 0.0, cum = 0.0;
    for (int i = 0; i < d; i++) {
        double fit = coef[0] + coef[1] * ((double)i / 32.0) + coef[2] * cos(om * (double)i) + coef[3] * sin(om * (double)i);
        double r = x[i] - fit;
        double a = fabs(r);
        ressum += a;
        cum += r;
        if (a > resmax) resmax = a;
        if (fabs(cum) > cummax) cummax = fabs(cum);
    }
    ft[0] = m;
    ft[1] = sd;
    ft[2] = d1max / sd;
    ft[3] = d2max / sd;
    ft[4] = rmmax / sd;
    ft[5] = ac1;
    ft[6] = r1;
    ft[7] = r2;
    ft[8] = resmax / sd;
    ft[9] = ressum / d / sd;
    /* 10th slot is mean|resid|/sd; max|cumsum| is folded in below: overwrite via extra weight space */
    /* NOTE: train.py emits 10 features where slot 9 is max|cumsum|/(8*sd); keep that convention: */
    ft[8] = resmax / sd;                 /* slot 8: max |resid| / sd            */
    ft[9] = cummax / (8.0 * sd);         /* slot 9: max |cumsum resid| /(8 sd)  */
    (void)ressum;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x52465331) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2];
    if (d < 2 || d > MAXD || F != 10 || nw != 16 + 4L * (3 * F + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + F;
    const float *W = sd + F;
    float bf; memcpy(&bf, W + F, 4);
    double bias = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out = 0;
    double ft[MAXF];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, ft);
        double z = bias;
        for (int j = 0; j < F; j++) z += W[j] * (ft[j] - (double)mu[j]) / (double)sd[j];
        out = z > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    free(x);
    free(hd);
    return 0;
}
```