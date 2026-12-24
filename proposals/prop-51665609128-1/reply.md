```hypothesis
Family: label-resid — a hand-crafted detrending/residual-feature linear model. Each 64-sample window is decoded
to values, a clamped 5-tap moving average is removed, and ~10 scalar features are computed that directly match
the three injected anomaly types: spike (max/mean-top3 |residual|, max |first diff|), level shift (max 8-wide
rolling mean of residual, second-half vs first-half residual mean), and frequency change (zero-crossing-count
difference between halves, log ratio of first-difference std between halves, rolling slope). A weighted logistic
regression (positives are ~10%) is trained on these features in numpy. Why it should win: label-linear must learn
byte-level tables that implicitly discover sinusoidal structure from 3600 examples, while these features are the
natural statistics of the anomaly generator, so far less data is needed and generalization to dev should be
stronger; inference is ~10 float features instead of 64 table lookups × classes, so cost per item should also be
lower. Failure mode: if the generator's anomalies are easily absorbed by the smooth sinusoid (e.g. quantization
noise swamps residuals) the feature model may underfit frequency changes; if dev accuracy is <= label-linear or
the zero-crossing features carry no weight, the hypothesis fails.
```

```python
"""label-resid: detrend + residual-statistic features + weighted logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Weights file: int32 magic 0x52455331, int32 F, float32 mu[F], inv_sd[F], w[F], b[1]."""
import json, math, struct, sys

import numpy as np

SEED = 1
ITERS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    """X: (n,64) float64 decoded sample values. Returns (n,F) float64."""
    n, d = X.shape
    idx = np.arange(d)
    m = np.zeros_like(X)
    for off in (-2, -1, 0, 1, 2):
        m += X[:, np.clip(idx + off, 0, d - 1)]
    m /= 5.0
    r = X - m
    a = np.abs(r)
    top3 = np.sort(a, axis=1)[:, -3:].mean(axis=1)
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(r, axis=1)], axis=1)
    roll = np.abs(cs[:, 8:] - cs[:, :-8]) / 8.0
    d1 = np.diff(X, axis=1)
    cs1 = np.concatenate([np.zeros((n, 1)), np.cumsum(d1, axis=1)], axis=1)
    roll1 = np.abs(cs1[:, 8:] - cs1[:, :-8]) / 8.0
    up = r > 0.0
    zc = (up[:, 1:] != up[:, :-1])
    zc_h1 = zc[:, :32].sum(axis=1)
    zc_h2 = zc[:, 32:].sum(axis=1)
    sd1a = d1[:, :32].std(axis=1)
    sd1b = d1[:, 32:].std(axis=1)
    d2 = np.diff(d1, axis=1)
    F = np.column_stack([
        a.max(axis=1),                                   # spike: max |residual|
        top3,                                            # spike: mean of top-3 |residual|
        roll.max(axis=1),                                # level shift: max 8-wide mean residual
        np.abs(r[:, 32:].mean(axis=1) - r[:, :32].mean(axis=1)),  # level shift: half-means
        np.abs(d1).max(axis=1),                          # spike: max step
        roll1.max(axis=1),                               # slope change
        zc_h2 - zc_h1,                                   # frequency change: zero crossings
        np.log((sd1b + 1e-3) / (sd1a + 1e-3)),           # frequency change: diff-std ratio
        np.abs(d2).mean(axis=1),                         # roughness
        a[:, 32:].max(axis=1) - a[:, :32].max(axis=1),   # where the big residual lives
    ])
    return F


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64).astype(np.float64)
    X = X * (8.0 / 255.0) - 4.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    Fraw = features(X)
    n, F = Fraw.shape
    mu = Fraw.mean(axis=0)
    sd = Fraw.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = (Fraw - mu) / sd
    np_ = int(y.sum())
    c = np.where(y > 0, max(1.0, min(20.0, (n - np_) / max(np_, 1))), 1.0)
    cw = c / c.sum()
    w = np.zeros(F)
    b = 0.0
    m = np.zeros(F); v = np.zeros(F); mb = 0.0; vb = 0.0
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = cw * (p - y)
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        m = 0.9 * m + 0.1 * gw; v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<ii", 0x52455331, F)
    out += mu.astype("<f4").tobytes()
    out += (1.0 / sd).astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N — residual-statistic features + logistic score.
 * Weights: int32 magic 0x52455331, int32 F, float32 mu[F], inv_sd[F], w[F], float32 b. */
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

#define D 64
#define NF 10

static void features(const double *x, double *F) {
    double m[D], r[D], a[D], cs[D + 1], d1[D - 1], cs1[D], d2[D - 2];
    for (int j = 0; j < D; j++) {
        m[j] = 0.0;
        for (int o = -2; o <= 2; o++) {
            int i = j + o; if (i < 0) i = 0; if (i >= D) i = D - 1;
            m[j] += x[i];
        }
        m[j] /= 5.0;
        r[j] = x[j] - m[j];
        a[j] = fabs(r[j]);
    }
    /* top-3 mean of |r| */
    double t1 = -1, t2 = -1, t3 = -1;
    for (int j = 0; j < D; j++) {
        if (a[j] > t1) { t3 = t2; t2 = t1; t1 = a[j]; }
        else if (a[j] > t2) { t3 = t2; t2 = a[j]; }
        else if (a[j] > t3) t3 = a[j];
    }
    cs[0] = 0.0;
    for (int j = 0; j < D; j++) cs[j + 1] = cs[j] + r[j];
    double rollmax = 0.0;
    for (int j = 0; j + 8 <= D; j++) {
        double v = fabs(cs[j + 8] - cs[j]) / 8.0;
        if (v > rollmax) rollmax = v;
    }
    for (int j = 0; j < D - 1; j++) d1[j] = x[j + 1] - x[j];
    cs1[0] = 0.0;
    for (int j = 0; j < D - 1; j++) cs1[j + 1] = cs1[j] + d1[j];
    double roll1max = 0.0;
    for (int j = 0; j + 8 <= D - 1; j++) {
        double v = fabs(cs1[j + 8] - cs1[j]) / 8.0;
        if (v > roll1max) roll1max = v;
    }
    for (int j = 0; j < D - 2; j++) d2[j] = d1[j + 1] - d1[j];
    int zc1 = 0, zc2 = 0;
    for (int j = 0; j < D - 1; j++) {
        int ch = ((r[j] > 0.0) != (r[j + 1] > 0.0));
        if (j < 32) zc1 += ch; else zc2 += ch;
    }
    double ma = 0, mb = 0;
    for (int j = 0; j < 32; j++) { ma += r[j]; mb += r[j + 32]; }
    ma /= 32.0; mb /= 32.0;
    double va = 0, vb = 0;
    for (int j = 0; j < 32; j++) {
        va += (d1[j] - (0.0)) * (d1[j]);           /* placeholder replaced below */
    }
    /* std of d1 halves (ddof=0): recompute means first */
    ma = 0; mb = 0;
    for (int j = 0; j < 32; j++) { ma += d1[j]; mb += d1[j + 32]; }
    ma /= 32.0; mb /= 32.0;
    va = 0; vb = 0;
    for (int j = 0; j < 32; j++) { va += (d1[j] - ma) * (d1[j] - ma); vb += (d1[j + 32] - mb) * (d1[j + 32] - mb); }
    va /= 32.0; vb /= 32.0;
    double amax1 = 0, amax2 = 0;
    for (int j = 0; j < 32; j++) { if (a[j] > amax1) amax1 = a[j]; if (a[j + 32] > amax2) amax2 = a[j + 32]; }
    double d2abs = 0;
    for (int j = 0; j < D - 2; j++) d2abs += fabs(d2[j]);
    d2abs /= (D - 2);
    double d1max = 0;
    for (int j = 0; j < D - 1; j++) if (fabs(d1[j]) > d1max) d1max = fabs(d1[j]);
    F[0] = a[0]; for (int j = 1; j < D; j++) if (a[j] > F[0]) F[0] = a[j];
    F[1] = (t1 + t2 + t3) / 3.0;
    F[2] = rollmax;
    F[3] = fabs(mb - ma);
    F[4] = d1max;
    F[5] = roll1max;
    F[6] = (double)(zc2 - zc1);
    F[7] = log((sqrt(vb) + 1e-3) / (sqrt(va) + 1e-3));
    F[8] = d2abs;
    F[9] = amax2 - amax1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x31 || wb[1] != 0x53 || wb[2] != 0x45 || wb[3] != 0x52) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    if (F != NF || nw != 8 + 4L * (3 * NF + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8);
    const float *isd = mu + F;
    const float *w = isd + F;
    const float *bp = w + F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double xv[D], Fv[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        for (int j = 0; j < D; j++) xv[j] = xi[j] * (8.0 / 255.0) - 4.0;
        features(xv, Fv);
        double s = (double)*bp;
        for (int j = 0; j < NF; j++) s += (double)w[j] * ((Fv[j] - (double)mu[j]) * (double)isd[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```