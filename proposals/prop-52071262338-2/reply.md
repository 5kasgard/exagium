```hypothesis
Family: label-anostat — 20 hand-crafted statistical features per 64-sample window (robust location/spread, first/second differences, MAD-based spike score, max split-point mean shift for level shifts, zero-crossing counts total and per half, full-window DFT magnitudes k=1..5, max |residual to 3-point moving average|, and max half-vs-half DFT magnitude difference for frequency changes), z-scored and classified by L2-regularized logistic regression.
Why: the card says anomalies are exactly spike / level-shift / frequency-change, and each has a direct cheap statistic; unlike learned table/conv families, features generalize across phase/frequency variation of normal sinusoids with only ~260 float weights, so inference is a few hundred instructions per item.
Expected: dev accuracy near 0.97–0.98 at well under 2000 instructions/item, beating the linear point (0.9595 @ 2394) on both axes.
Falsified if tuning-split accuracy stays at majority (~0.90) or dev accuracy < 0.96.
```

```python
"""label-anostat: statistical anomaly features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Features (20, computed identically in infer.c): mean, std, min, max, range, mean|d1|,
max|d1|, max|d2|, max|v-med|/MAD, max split-point |mean diff| (s=8..56), zero crossings
of v-mean, |zc(first half)-zc(second half)|, DFT |mag| k=1..5 (full window), max|resid
to 3-point moving average|, mean|resid|, max_k |DFT_k(first half)-DFT_k(second half)|.
Weights: int32 magic 0x414E4F53, int32 F, float32 mean[F], sd[F], w[F], bias."""
import json, struct, sys

import numpy as np

MAGIC = 0x414E4F53
F = 20
L2 = 1e-3
EPOCHS = 4000
LRS = [0.05, 0.2, 0.8]
BOFFS = [-0.4, -0.2, 0.0, 0.2, 0.4]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(V):
    V = V.astype(np.float64)
    n = V.shape[0]
    out = np.empty((n, F))
    mean = V.sum(1) / 64.0
    dev = V - mean[:, None]
    out[:, 0] = mean
    out[:, 1] = np.sqrt((dev * dev).sum(1) / 64.0)
    mn, mx = V.min(1), V.max(1)
    out[:, 2] = mn
    out[:, 3] = mx
    out[:, 4] = mx - mn
    ad1 = np.abs(V[:, 1:] - V[:, :-1])
    out[:, 5] = ad1.sum(1) / 63.0
    out[:, 6] = ad1.max(1)
    out[:, 7] = np.abs(V[:, 2:] - V[:, :-2]).max(1)
    srt = np.sort(V, axis=1)
    med = (srt[:, 31] + srt[:, 32]) / 2.0
    ad = np.abs(V - med[:, None])
    ads = np.sort(ad, axis=1)
    madi = (ads[:, 31] + ads[:, 32]) / 2.0
    spike = np.zeros(n)
    m = madi > 0
    spike[m] = ad.max(1)[m] / madi[m]
    out[:, 8] = spike
    cs = np.zeros((n, 65))
    cs[:, 1:] = np.cumsum(V, axis=1)
    s_idx = np.arange(8, 57)
    m1 = cs[:, 8:57] / s_idx
    m2 = (cs[:, 64:65] - cs[:, 8:57]) / (64 - s_idx)
    out[:, 9] = np.abs(m1 - m2).max(1)
    sgn = np.sign(dev)
    out[:, 10] = (sgn[:, 1:] * sgn[:, :-1] < 0).sum(1)
    zc1 = (sgn[:, 0:31] * sgn[:, 1:32] < 0).sum(1)
    zc2 = (sgn[:, 32:63] * sgn[:, 33:] < 0).sum(1)
    out[:, 11] = np.abs(zc1 - zc2)
    ang = (2.0 * np.pi / 64.0) * np.outer(np.arange(64), np.arange(1, 6))
    re, im = V @ np.cos(ang), V @ np.sin(ang)
    out[:, 12:17] = np.sqrt(re * re + im * im) / 64.0
    sm = (V[:, :-2] + V[:, 1:-1] + V[:, 2:]) / 3.0
    r = np.abs(V[:, 1:-1] - sm)
    out[:, 17] = r.max(1)
    out[:, 18] = r.sum(1) / 62.0
    ang32 = (2.0 * np.pi / 32.0) * np.outer(np.arange(32), np.arange(1, 4))
    h1, h2 = V[:, :32], V[:, 32:]
    g1 = np.sqrt((h1 @ np.cos(ang32)) ** 2 + (h1 @ np.sin(ang32)) ** 2)
    g2 = np.sqrt((h2 @ np.cos(ang32)) ** 2 + (h2 @ np.sin(ang32)) ** 2)
    out[:, 19] = np.abs(g1 - g2).max(1)
    return out


def fit(X, y, lr):
    n, k = X.shape
    w = np.zeros(k)
    b = 0.0
    for _ in range(EPOCHS):
        p = 1.0 / (1.0 + np.exp(-(X @ w + b)))
        g = p - y
        w -= lr * (X.T @ g / n + L2 * w)
        b -= lr * g.sum() / n
    return w, b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    Xr = records(sys.argv[2])
    for r in Xr:
        assert len(r) == d
    V = np.frombuffer(b"".join(Xr), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = V.shape[0]
    X = feats(V)
    ntr = n - n // 5  # tuning split: last 20% in file order
    mu_t, sd_t = X[:ntr].mean(0), X[:ntr].std(0)
    sd_t[sd_t == 0] = 1.0
    Zt = (X[:ntr] - mu_t) / sd_t
    yt = y[:ntr]
    best, best_lr = -1.0, LRS[0]
    for lr in LRS:
        w, b = fit(Zt, yt, lr)
        acc = ((Zt @ w + b) > 0).astype(np.float64).mean()
        if acc > best:
            best, best_lr = acc, lr
    w, b = fit(Zt, yt, best_lr)
    sc = Zt @ w + b
    best_boff, best_ba = 0.0, -1.0
    for bo in BOFFS:
        acc = ((sc + bo) > 0).astype(np.float64).mean()
        if acc > best_ba:
            best_ba, best_boff = acc, bo
    # final: standardize and train on all of train.in
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    w, b = fit(Z, y, best_lr)
    bias = np.float32(b + best_boff)
    out = struct.pack("<ii", MAGIC, F)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", bias)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anostat: ./infer weights.bin in.rec N — 20 statistical features + logistic score.
 * Weights: int32 magic 0x414E4F53, int32 F=20, float32 mean[F], sd[F], w[F], bias. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 20
#define MAGIC 0x414E4F53

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void features(const unsigned char *b, double *f) {
    double v[64], srt[64], cs[65];
    double sum = 0, ss = 0, mn = 1e30, mx = -1e30;
    for (int i = 0; i < 64; i++) {
        v[i] = (double)b[i];
        sum += v[i];
        if (v[i] < mn) mn = v[i];
        if (v[i] > mx) mx = v[i];
    }
    double mean = sum / 64.0;
    for (int i = 0; i < 64; i++) { double d = v[i] - mean; ss += d * d; }
    f[0] = mean;
    f[1] = sqrt(ss / 64.0);
    f[2] = mn;
    f[3] = mx;
    f[4] = mx - mn;
    double s1 = 0, m1x = 0, m2x = 0;
    for (int i = 0; i < 63; i++) { double a = fabs(v[i + 1] - v[i]); s1 += a; if (a > m1x) m1x = a; }
    for (int i = 0; i < 62; i++) { double a = fabs(v[i + 2] - v[i]); if (a > m2x) m2x = a; }
    f[5] = s1 / 63.0;
    f[6] = m1x;
    f[7] = m2x;
    memcpy(srt, v, sizeof srt);
    qsort(srt, 64, sizeof(double), cmpd);
    double med = (srt[31] + srt[32]) / 2.0, madi, mxad = 0;
    for (int i = 0; i < 64; i++) srt[i] = fabs(v[i] - med);
    qsort(srt, 64, sizeof(double), cmpd);
    madi = (srt[31] + srt[32]) / 2.0;
    for (int i = 0; i < 64; i++) { double a = fabs(v[i] - med); if (a > mxad) mxad = a; }
    f[8] = madi > 0 ? mxad / madi : 0.0;
    cs[0] = 0;
    for (int i = 0; i < 64; i++) cs[i + 1] = cs[i] + v[i];
    double shift = 0;
    for (int s = 8; s <= 56; s++) {
        double a = fabs(cs[s] / s - (cs[64] - cs[s]) / (64 - s));
        if (a > shift) shift = a;
    }
    f[9] = shift;
    int zc = 0, zc1 = 0, zc2 = 0;
    for (int i = 0; i < 63; i++) {
        double a = v[i] - mean, b2 = v[i + 1] - mean;
        if ((a > 0 && b2 < 0) || (a < 0 && b2 > 0)) zc++;
    }
    for (int i = 0; i < 31; i++) {
        double a = v[i] - mean, b2 = v[i + 1] - mean;
        if ((a > 0 && b2 < 0) || (a < 0 && b2 > 0)) zc1++;
    }
    for (int i = 32; i < 63; i++) {
        double a = v[i] - mean, b2 = v[i + 1] - mean;
        if ((a > 0 && b2 < 0) || (a < 0 && b2 > 0)) zc2++;
    }
    f[10] = (double)zc;
    f[11] = fabs((double)zc1 - (double)zc2);
    for (int k = 1; k <= 5; k++) {
        double re = 0, im = 0;
        for (int i = 0; i < 64; i++) {
            double a = (2.0 * M_PI / 64.0) * k * i;
            re += v[i] * cos(a);
            im += v[i] * sin(a);
        }
        f[11 + k] = sqrt(re * re + im * im) / 64.0;
    }
    double rmax = 0, rsum = 0;
    for (int i = 1; i < 63; i++) {
        double s = (v[i - 1] + v[i] + v[i + 1]) / 3.0, a = fabs(v[i] - s);
        if (a > rmax) rmax = a;
        rsum += a;
    }
    f[17] = rmax;
    f[18] = rsum / 62.0;
    double dh = 0;
    for (int k = 1; k <= 3; k++) {
        double re1 = 0, im1 = 0, re2 = 0, im2 = 0;
        for (int i = 0; i < 32; i++) {
            double a = (2.0 * M_PI / 32.0) * k * i;
            re1 += v[i] * cos(a);
            im1 += v[i] * sin(a);
            re2 += v[32 + i] * cos(a);
            im2 += v[32 + i] * sin(a);
        }
        double d = fabs(sqrt(re1 * re1 + im1 * im1) - sqrt(re2 * re2 + im2 * im2));
        if (d > dh) dh = d;
    }
    f[19] = dh;
}

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END);
    *n = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw != 8 + 12L * F + 4) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4);
    memcpy(&nf, wb + 4, 4);
    if (magic != MAGIC || nf != F) { fprintf(stderr, "bad weights\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + F, *w = sd + F;
    float bias;
    memcpy(&bias, wb + 8 + 12L * F, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[F];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, f);
        double s = bias;
        for (int j = 0; j < F; j++) {
            double z = sd[j] > 0.0f ? (f[j] - mu[j]) / sd[j] : 0.0;
            s += w[j] * z;
        }
        unsigned char out = s > 0.0 ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```