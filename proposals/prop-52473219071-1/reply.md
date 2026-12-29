```hypothesis
Family: label-featanom — a small handcrafted time-series feature extractor (robust noise-scaled spike/level-shift/frequency features) plus a logistic head, trained in train.py and reimplemented in infer.c.
Why: the anomalies are generative (single spike, mean shift of one half, frequency change), so a few robust features — max second-difference residual, max one-step jump, half-mean shift, lag-1 correlation, peak-to-peak, residual RMS, heavy-tail fraction, all normalized by a median-based noise scale — separate classes almost linearly, unlike label-linear whose per-byte table cannot see position-independent events. Result that would falsify: dev accuracy not beating label-linear (or majority) would show the feature set misses the injected mechanisms.
Deterministic: no RNG, full-batch Adam; class weight and decision threshold chosen on the tuning split (last 20% of train.in, file order), then refit on all of train.
```

```python
"""label-featanom: handcrafted robust time-series features + weighted logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Features (all scaled by a median-absolute-difference noise estimate s):
  f0 max|second difference|/s, f1 max|first difference|/s, f2 |mean(half2)-mean(half1)|/s,
  f3 lag-1 Pearson correlation of levels, f4 (max-min)/s, f5 rms(second difference)/s,
  f6 fraction of |z|>3 (z from global mean/sd).
Class weight and logit threshold tuned on the tuning split (last 20% of train.in, file order),
then the model is refit on all of train. Weights format: int32 magic,d,D,C then float32 mu[D],inv[D],w[D],b."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x46534331
GRID_W = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
GRID_T = [0.5, 0.4, 0.6, 0.3, 0.7]
STEPS, LR = 3000, 0.05
EPS = 1e-9


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, d = v.shape
    half = d // 2
    mu = v.mean(1, keepdims=True)
    sd = np.maximum(v.std(1, keepdims=True), 1e-9)
    z = (v - mu) / sd
    diff = v[:, 1:] - v[:, :-1]
    s = np.maximum(np.median(np.abs(diff), axis=1) / 0.6745, 1e-6)
    r = v[:, 1:-1] - (v[:, :-2] + v[:, 2:]) * 0.5
    f0 = np.abs(r).max(1) / s
    f1 = np.abs(diff).max(1) / s
    f2 = np.abs(v[:, half:].mean(1) - v[:, :half].mean(1)) / s
    dz = v - mu
    f3 = (dz[:, :-1] * dz[:, 1:]).sum(1) / ((dz[:, :-1] ** 2).sum(1) + EPS)
    f4 = (v.max(1) - v.min(1)) / s
    f5 = np.sqrt((r ** 2).mean(1)) / s
    f6 = (np.abs(z) > 3.0).mean(1)
    return np.stack([f0, f1, f2, f3, f4, f5, f6], axis=1)


def fit(F, y, cw):
    mu = F.mean(0)
    inv = 1.0 / np.maximum(F.std(0), 1e-9)
    Z = (F - mu) * inv
    n, D = Z.shape
    w = np.zeros(D)
    b = 0.0
    mw = np.zeros(D); vw = np.zeros(D)
    sw = np.zeros(D); sv = np.zeros(D)
    yf = y.astype(np.float64)
    for t in range(1, STEPS + 1):
        a = Z @ w + b
        # weighted BCE gradient
        p = 1.0 / (1.0 + np.exp(-a))
        gsig = (cw * yf * (p - 1.0) + (1.0 - yf) * p) / n
        gw = Z.T @ gsig
        gb = gsig.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        sw = 0.9 * sw + 0.1 * gb; sv = 0.999 * sv + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (sw / (1 - 0.9 ** t)) / (np.sqrt(sv / (1 - 0.999 ** t)) + 1e-8)
    return mu, inv, w, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    F = feats(X)
    cut = n - n // 5  # tuning split: last 20%, file order
    Ft, yt = F[:cut], y[:cut]
    Fv, yv = F[cut:], y[cut:]
    best = (-1.0, GRID_W[0], GRID_T[0])
    for cw in GRID_W:
        mu, inv, w, b = fit(Ft, yt, cw)
        p = 1.0 / (1.0 + np.exp(-((Fv - mu) * inv @ w + b)))
        for th in GRID_T:
            acc = ((p >= th).astype(np.int64) == yv).mean()
            if acc > best[0] + 1e-12:
                best = (acc, cw, th)
    _, cw, th = best
    mu, inv, w, b = fit(F, y, cw)
    b_eff = b - math.log(th / (1.0 - th))  # predict 1 iff score > 0
    d = card["input"]["bytes"]
    D = F.shape[1]
    out = struct.pack("<4i", MAGIC, d, D, 2)
    out += np.concatenate([mu, inv, w, [b_eff]]).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featanom: ./infer weights.bin in.rec N
 * Recomputes the robust time-series features of train.py in double precision and applies a
 * linear score; output record is one byte, the class (score > 0 -> 1 else 0).
 * Weights: int32 magic,d,D,C then float32 mu[D], inv[D], w[D], b. */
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void features(const unsigned char *xb, int d, const double *mu, const double *inv,
                     const double *w, double *score_out) {
    double *v = malloc(sizeof(double) * d);
    double *df = malloc(sizeof(double) * (d > 1 ? d - 1 : 1));
    double *ad = malloc(sizeof(double) * (d > 1 ? d - 1 : 1));
    double *r = malloc(sizeof(double) * (d > 2 ? d - 2 : 1));
    for (int i = 0; i < d; i++) v[i] = (double)xb[i] / 255.0 * 8.0 - 4.0;
    int m = d - 1;
    double vsum = 0.0;
    for (int i = 0; i < d; i++) vsum += v[i];
    double vmu = vsum / d;
    double var = 0.0;
    for (int i = 0; i < d; i++) var += (v[i] - vmu) * (v[i] - vmu);
    var /= d;
    double sd = sqrt(var); if (sd < 1e-9) sd = 1e-9;
    double jmax = 0.0;
    for (int i = 0; i < m; i++) {
        df[i] = v[i + 1] - v[i];
        ad[i] = fabs(df[i]);
        if (ad[i] > jmax) jmax = ad[i];
    }
    qsort(ad, m, sizeof(double), cmpd);
    double s = ad[m / 2] / 0.6745; if (s < 1e-6) s = 1e-6;
    double rmax = 0.0, rsq = 0.0;
    for (int i = 1; i < d - 1; i++) {
        double ri = v[i] - (v[i - 1] + v[i + 1]) * 0.5;
        if (fabs(ri) > rmax) rmax = fabs(ri);
        rsq += ri * ri;
    }
    rmax /= s;
    double rms_r = sqrt(rsq / (d - 2)) / s;
    int half = d / 2;
    double s1 = 0.0, s2 = 0.0;
    for (int i = 0; i < half; i++) s1 += v[i];
    for (int i = half; i < d; i++) s2 += v[i];
    double shift = fabs(s2 / (d - half) - s1 / half) / s;
    double num = 0.0, den = 0.0, vmin = v[0], vmax = v[0], fz = 0.0;
    for (int i = 0; i < m; i++) {
        double a = v[i] - vmu, b2 = v[i + 1] - vmu;
        num += a * b2; den += a * a;
        if (v[i + 1] < vmin) vmin = v[i + 1];
        if (v[i + 1] > vmax) vmax = v[i + 1];
    }
    for (int i = 0; i < d; i++) {
        double z = (v[i] - vmu) / sd;
        if (fabs(z) > 3.0) fz += 1.0;
    }
    fz /= d;
    double rho = num / (den + 1e-9);
    double p2p = (vmax - vmin) / s;
    double f[7] = {rmax, jmax / s, shift, rho, p2p, rms_r, fz};
    double sc = 0.0;
    for (int i = 0; i < 7 && i < 64; i++) sc += w[i] * ((f[i] - mu[i]) * inv[i]);
    *score_out = sc;
    free(v); free(df); free(ad); free(r);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, D, C;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&D, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != 0x46534331 || C != 2) { fprintf(stderr, "bad weights\n"); return 3; }
    if (d < 2 || d > 65536 || D < 1 || D > 64) { fprintf(stderr, "bad weights\n"); return 3; }
    if (nw != 16 + 4L * (3L * D + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *par = (const float *)(wb + 16);
    const float *mu = par, *inv = par + D, *w = par + 2 * D;
    double b = (double)par[3 * D];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double dm[D];
        for (int j = 0; j < D; j++) { dm[j] = mu[j]; }
        double di[D], dw[D];
        for (int j = 0; j < D; j++) { di[j] = inv[j]; dw[j] = w[j]; }
        double score;
        features(xi, d, dm, di, dw, &score);
        score += b;
        unsigned char out = score > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```