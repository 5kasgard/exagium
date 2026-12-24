```hypothesis
Family: label-featanom — handcrafted signal features (spike residual vs 9-tap moving average, max/mean second
difference, half-mean and 16-block mean contrast for level shifts, band energy ratio k=6..16 vs k=1..5 of the DFT
for frequency changes, sd, lag-1 diff energy, range, kurtosis) fed to a deterministic L2 logistic regression.
Why: the anomalies are injected parametric corruptions of a smooth sinusoid; 9 interpretable features target each
injection mode directly (spike -> f0/f1, level shift -> f2/f3, freq change -> f4/f6), so a linear head on them should
beat a learned per-byte linear table that must discover these statistics from raw bytes. Features are computed in
O(64*16) per item, so inference cost is comparable to or below the table family.
Falsification: if dev accuracy is <= label-linear's dev accuracy (or the residual features show no separation
between classes on the tuning split), the hypothesis is wrong.
```

```python
"""label-featanom: handcrafted anomaly features + deterministic logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (no RNG; single thread; numpy only)
Features per 64-byte window (decoded v = x*8/255 - 4):
 f0 max|v - movavg9(v)|/sd          (spike)
 f1 max|second difference|/sd       (spike / freq change)
 f2 |mean(v[32:]) - mean(v[:32])|/sd (level shift)
 f3 max_j |blockmean16_j - mean(rest)|/sd (level shift anywhere)
 f4 sum_{k=6..16} A_k^2 / (sum_{k=1..5} A_k^2 + 1e-9)   (frequency change)
 f5 sd, f6 mean|diff(v)|, f7 max-min, f8 mean(z^4) (kurtosis)
Weights: int32 magic 0x31414546, D, C=2; float32 mean[D], sd[D], w[D], b[1].
Score s = b + w.(f-mean)/sd; class = s > 0 ? 1 : 0."""
import json, struct, sys

import numpy as np

D = 9
MAGIC = 0x31414546


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(x):
    # x: uint8 array length 64 -> 9 float64 features
    v = x.astype(np.float64) * 8.0 / 255.0 - 4.0
    n = len(v)
    mu = v.mean()
    sd = v.std() + 1e-9
    # f0: residual vs centered moving average, window 9
    c = np.cumsum(np.concatenate(([0.0], v)))
    m = np.empty(n)
    for i in range(n):
        lo, hi = max(0, i - 4), min(n, i + 5)
        m[i] = (c[hi] - c[lo]) / (hi - lo)
    f0 = np.abs(v - m).max() / sd
    # f1: max |second difference|
    d2 = v[2:] - 2.0 * v[1:-1] + v[:-2]
    f1 = np.abs(d2).max() / sd
    # f2: half-mean contrast
    f2 = abs(v[n // 2:].mean() - v[:n // 2].mean()) / sd
    # f3: 16-block vs rest contrast
    f3 = 0.0
    total = v.sum()
    for j in range(4):
        bm = v[j * 16:(j + 1) * 16].mean()
        rest = (total - bm * 16.0) / (n - 16)
        f3 = max(f3, abs(bm - rest) / sd)
    # f4: band energy ratio via DFT magnitudes k=1..16
    t = np.arange(n) * 2.0 * np.pi / n
    lo_e, hi_e = 1e-9, 0.0
    for k in range(1, 17):
        a = np.dot(v, np.cos(k * t))
        bq = np.dot(v, np.sin(k * t))
        e = a * a + bq * bq
        if k <= 5:
            lo_e += e
        else:
            hi_e += e
    f4 = hi_e / lo_e
    f5 = sd
    f6 = np.abs(np.diff(v)).mean()
    f7 = v.max() - v.min()
    z = (v - mu) / sd
    f8 = np.mean(z ** 4)
    return np.array([f0, f1, f2, f3, f4, f5, f6, f7, f8])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64, "this family assumes 64-byte windows"
    recs = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = np.stack([features(r[:d]) for r in recs])
    mu = F.mean(axis=0)
    s = F.std(axis=0)
    s[s < 1e-12] = 1.0
    Z = (F - mu) / s
    n = len(y)
    np_pos = y.sum()
    wpos = (n - np_pos) / max(np_pos, 1.0)   # balance classes
    wgt = np.where(y > 0.5, wpos, 1.0)
    w = np.zeros(D)
    b = 0.0
    lr, l2, iters = 0.3, 1e-4, 4000
    for _ in range(iters):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) * wgt / wgt.sum()
        gw = Z.T @ g + l2 * w
        gb = g.sum()
        w -= lr * gw
        b -= lr * gb
    out = struct.pack("<3i", MAGIC, D, 2)
    out += mu.astype("<f4").tobytes()
    out += s.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featanom: ./infer weights.bin in.rec N
 * Recomputes the 9 handcrafted anomaly features (see train.py) and thresholds a linear score.
 * Weights: int32 magic 0x31414546, D, C(=2); float32 mean[D], sd[D], w[D], b[1]. */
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

#define D 9

static void features(const unsigned char *x, int d, double *f) {
    double v[64], csum[65];
    if (d > 64) d = 64;
    double total = 0.0, sum2 = 0.0;
    for (int i = 0; i < d; i++) {
        v[i] = x[i] * 8.0 / 255.0 - 4.0;
        total += v[i]; sum2 += v[i] * v[i];
    }
    double mu = total / d;
    double var = sum2 / d - mu * mu;
    if (var < 0) var = 0;
    double sd = sqrt(var) + 1e-9;
    csum[0] = 0.0;
    for (int i = 0; i < d; i++) csum[i + 1] = csum[i] + v[i];
    /* f0: residual vs moving average window 9 */
    double f0 = 0.0;
    for (int i = 0; i < d; i++) {
        int lo = i - 4 < 0 ? 0 : i - 4, hi = i + 5 > d ? d : i + 5;
        double m = (csum[hi] - csum[lo]) / (hi - lo);
        double a = fabs(v[i] - m) / sd;
        if (a > f0) f0 = a;
    }
    /* f1: max |second difference| */
    double f1 = 0.0;
    for (int i = 0; i + 2 < d; i++) {
        double a = fabs(v[i + 2] - 2.0 * v[i + 1] + v[i]) / sd;
        if (a > f1) f1 = a;
    }
    /* f2: half-mean contrast */
    int h = d / 2, nh = d - h;
    double m1 = 0.0, m2 = 0.0;
    for (int i = 0; i < h; i++) m1 += v[i];
    for (int i = h; i < d; i++) m2 += v[i];
    double f2 = fabs(m2 / nh - m1 / h) / sd;
    /* f3: 16-block vs rest */
    double f3 = 0.0;
    int bl = d / 4;
    for (int j = 0; j < 4; j++) {
        double bm = 0.0;
        for (int i = j * bl; i < (j + 1) * bl; i++) bm += v[i];
        bm /= bl;
        double rest = (total - bm * bl) / (d - bl);
        double a = fabs(bm - rest) / sd;
        if (a > f3) f3 = a;
    }
    /* f4: band energy ratio k=1..16 */
    double lo_e = 1e-9, hi_e = 0.0;
    for (int k = 1; k <= 16; k++) {
        double a = 0.0, bq = 0.0;
        for (int i = 0; i < d; i++) {
            double ph = 2.0 * M_PI * k * i / d;
            a += v[i] * cos(ph);
            bq += v[i] * sin(ph);
        }
        double e = a * a + bq * bq;
        if (k <= 5) lo_e += e; else hi_e += e;
    }
    /* f5 sd, f6 mean|diff|, f7 range, f8 kurtosis */
    double f6 = 0.0, vmin = v[0], vmax = v[0], k4 = 0.0;
    for (int i = 0; i + 1 < d; i++) f6 += fabs(v[i + 1] - v[i]);
    f6 /= (d - 1);
    for (int i = 0; i < d; i++) {
        if (v[i] < vmin) vmin = v[i];
        if (v[i] > vmax) vmax = v[i];
        double z = (v[i] - mu) / sd;
        k4 += z * z * z * z;
    }
    f[0] = f0; f[1] = f1; f[2] = f2; f[3] = f3; f[4] = hi_e / lo_e;
    f[5] = sd; f[6] = f6; f[7] = vmax - vmin; f[8] = k4 / d;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    if (nw_check: ; ) {}
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x31414546) { fprintf(stderr, "bad weights\n"); return 3; }
    int dim = hd[1], C = hd[2];
    if (dim != D || C != 2 || nw != 12 + 4L * (3 * dim + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = (const float *)(hd + 3);
    const float *sd = mean + dim;
    const float *w = sd + dim;
    const float *b = w + dim;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best;
    uint32_t one = 1;
    double f[D];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D * 0 + 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, (int)k, f);
        double s = b[0];
        for (int j = 0; j < D; j++) {
            double z = (f[j] - (double)mean[j]) / (double)sd[j];
            s += (double)w[j] * z;
        }
        best = s > 0.0 ? 1 : 0;
        put_rec(stdout, &best, one);
    }
    return 0;
}
```

Note: remove the stray `if (nw_check: ; ) {}` line — corrected full file below (use this one):

```c
/* label-featanom: ./infer weights.bin in.rec N
 * Recomputes the 9 handcrafted anomaly features (see train.py) and thresholds a linear score.
 * Weights: int32 magic 0x31414546, D, C(=2); float32 mean[D], sd[D], w[D], b[1]. */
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

#define D 9

static void features(const unsigned char *x, int d, double *f) {
    double v[64], csum[65];
    if (d > 64) d = 64;
    double total = 0.0, sum2 = 0.0;
    for (int i = 0; i < d; i++) {
        v[i] = x[i] * 8.0 / 255.0 - 4.0;
        total += v[i]; sum2 += v[i] * v[i];
    }
    double mu = total / d;
    double var = sum2 / d - mu * mu;
    if (var < 0) var = 0;
    double sd = sqrt(var) + 1e-9;
    csum[0] = 0.0;
    for (int i = 0; i < d; i++) csum[i + 1] = csum[i] + v[i];
    double f0 = 0.0;
    for (int i = 0; i < d; i++) {
        int lo = i - 4 < 0 ? 0 : i - 4, hi = i + 5 > d ? d : i + 5;
        double m = (csum[hi] - csum[lo]) / (hi - lo);
        double a = fabs(v[i] - m) / sd;
        if (a > f0) f0 = a;
    }
    double f1 = 0.0;
    for (int i = 0; i + 2 < d; i++) {
        double a = fabs(v[i + 2] - 2.0 * v[i + 1] + v[i]) / sd;
        if (a > f1) f1 = a;
    }
    int h = d / 2, nh = d - h;
    double m1 = 0.0, m2 = 0.0;
    for (int i = 0; i < h; i++) m1 += v[i];
    for (int i = h; i < d; i++) m2 += v[i];
    double f2 = fabs(m2 / nh - m1 / h) / sd;
    double f3 = 0.0;
    int bl = d / 4;
    for (int j = 0; j < 4; j++) {
        double bm = 0.0;
        for (int i = j * bl; i < (j + 1) * bl; i++) bm += v[i];
        bm /= bl;
        double rest = (total - bm * bl) / (d - bl);
        double a = fabs(bm - rest) / sd;
        if (a > f3) f3 = a;
    }
    double lo_e = 1e-9, hi_e = 0.0;
    for (int k = 1; k <= 16; k++) {
        double a = 0.0, bq = 0.0;
        for (int i = 0; i < d; i++) {
            double ph = 2.0 * M_PI * k * i / d;
            a += v[i] * cos(ph);
            bq += v[i] * sin(ph);
        }
        double e = a * a + bq * bq;
        if (k <= 5) lo_e += e; else hi_e += e;
    }
    double f6 = 0.0, vmin = v[0], vmax = v[0], k4 = 0.0;
    for (int i = 0; i + 1 < d; i++) f6 += fabs(v[i + 1] - v[i]);
    f6 /= (d - 1);
    for (int i = 0; i < d; i++) {
        if (v[i] < vmin) vmin = v[i];
        if (v[i] > vmax) vmax = v[i];
        double z = (v[i] - mu) / sd;
        k4 += z * z * z * z;
    }
    f[0] = f0; f[1] = f1; f[2] = f2; f[3] = f3; f[4] = hi_e / lo_e;
    f[5] = sd; f[6] = f6; f[7] = vmax - vmin; f[8] = k4 / d;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x31414546) { fprintf(stderr, "bad weights\n"); return 3; }
    int dim = hd[1], C = hd[2];
    if (dim != D || C != 2 || nw != 12 + 4L * (3 * dim + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = (const float *)(hd + 3);
    const float *sd = mean + dim;
    const float *w = sd + dim;
    const float *b = w + dim;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best;
    uint32_t one = 1;
    double f[D];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, (int)k, f);
        double s = b[0];
        for (int j = 0; j < D; j++) {
            double z = (f[j] - (double)mean[j]) / (double)sd[j];
            s += (double)w[j] * z;
        }
        best = s > 0.0 ? 1 : 0;
        put_rec(stdout, &best, one);
    }
    return 0;
}
```