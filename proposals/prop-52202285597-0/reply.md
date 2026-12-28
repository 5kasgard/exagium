```hypothesis
Family: stat-quad — 24 hand-crafted robust window statistics (mean, std, min/max, MAD, first/second
difference magnitude and max, half-window mean/std contrast, zero crossings, least-squares slope,
residual std/max, tail counts, half-window roughness contrast) expanded with all quadratic products
(324 features) and L2-regularized logistic regression.
Why: the three anomaly types are exactly what these statistics separate — spikes dominate max|Δ²| and
max|residual|, level shifts dominate the half-mean contrast, frequency changes dominate roughness and
zero-crossing contrasts — and a quadratic layer on ~24 near-independent statistics needs far fewer
parameters than feature-learning families, so 4000 training rows suffice. Quadratic terms capture
interactions like "large std AND asymmetric halves".
Cost: no table lookups, one 64-sample pass plus a 324-dot product → well under featlog's 4433 instr/item.
Falsification: dev accuracy < 0.96 (below featlog), or accuracy ≤ label-linear at higher cost per item.
```

```python
"""stat-quad: robust window statistics + quadratic-expansion logistic regression for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, single thread)
Features are computed on bytes decoded as z = byte*8/255 - 4 (the card's quantization inverse).
Feature vector: 24 base statistics, then all pairwise products i<=j (24 + 300 = 324 dims), standardized
with train statistics. Full-batch Adam logistic regression, L2 1e-3, 3000 steps.
Weights format: int32 magic 0x53515231, d, p (base features), q (total); float32 mu[q], sd[q], w[q], b."""
import json, struct, sys

import numpy as np

MAGIC = 0x53515231
ITERS, LR, L2 = 3000, 0.05, 1e-3


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def base_feats(X):
    n, d = X.shape
    h = d // 2
    mean = X.mean(1)
    xc = X - mean[:, None]
    sd = np.sqrt((xc * xc).mean(1))
    sd_safe = np.maximum(sd, 1e-12)
    mad = np.abs(xc).mean(1)
    d1 = np.abs(np.diff(X, axis=1))
    d2 = np.abs(np.diff(X, 2, axis=1))
    m1 = X[:, :h].mean(1)
    m2 = X[:, h:].mean(1)
    s1 = X[:, :h].std(1)
    s2 = X[:, h:].std(1)
    zc = (np.diff((X > mean[:, None]).astype(np.int8), axis=1) != 0).sum(1).astype(np.float64)
    t = np.arange(d, dtype=np.float64)
    t = t - t.mean()
    slope = (xc @ t) / (t * t).sum()
    resid = X - mean[:, None] - np.outer(slope, t)
    rstd = np.sqrt((resid * resid).mean(1))
    rmax = np.abs(resid).max(1)
    xmax = np.abs(xc).max(1)
    hi = (X > mean[:, None] + 2.5 * sd_safe[:, None]).sum(1).astype(np.float64)
    lo = (X < mean[:, None] - 2.5 * sd_safe[:, None]).sum(1).astype(np.float64)
    rd1a = d1[:, :h - 1].mean(1)
    rd1b = d1[:, h - 1:].mean(1)
    rd2a = d2[:, :h - 2].mean(1)
    rd2b = d2[:, h - 2:].mean(1)
    return np.stack([mean, sd, X.min(1), X.max(1), mad,
                     d1.mean(1), d1.max(1), d2.mean(1), d2.max(1),
                     m1, m2, s1, s2, zc, slope, rstd, rmax, xmax, hi, lo,
                     rd1a, rd1b, rd2a, rd2b], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    X = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = base_feats(X)
    p = F.shape[1]
    iu, ju = np.triu_indices(p)
    Z = np.concatenate([F, F[:, iu] * F[:, ju]], axis=1)
    mu = Z.mean(0)
    sd = Z.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Zs = (Z - mu) / sd
    n, q = Zs.shape
    w = np.zeros(q)
    b = 0.0
    mw = np.zeros(q)
    vw = np.zeros(q)
    mb = vb = 0.0
    for t in range(1, ITERS + 1):
        s = np.clip(Zs @ w + b, -30.0, 30.0)
        pr = 1.0 / (1.0 + np.exp(-s))
        g = (pr - y) / n
        gw = Zs.T @ g + L2 * w
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw
        vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, d, p, q)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", np.float32(b))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* stat-quad infer: ./infer weights.bin in.rec N
 * Recomputes the same 24 statistics + quadratic expansion as train.py, standardizes with stored
 * mu/sd, scores with stored logistic weights, outputs class 1 if score >= 0.
 * Weights format: int32 magic 0x53515231, d, p, q; float32 mu[q], sd[q], w[q], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *slurp(const char *path, long *n) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(3); }
    fseek(f, 0, SEEK_END);
    *n = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", path); exit(3); }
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

static void put_rec(FILE *f, unsigned char c) {
    unsigned char h[4] = {1, 0, 0, 0};
    fwrite(h, 1, 4, f);
    fwrite(&c, 1, 1, f);
}

static void features(const unsigned char *xb, int d, double *f) {
    double *v = malloc(sizeof(double) * (size_t)d);
    if (!v) exit(3);
    double mean = 0.0;
    for (int i = 0; i < d; i++) { v[i] = xb[i] * (8.0 / 255.0) - 4.0; mean += v[i]; }
    mean /= d;
    double var = 0.0, mad = 0.0, xmax = 0.0, mn = v[0], mx = v[0];
    for (int i = 0; i < d; i++) {
        double dv = v[i] - mean, ad = fabs(dv);
        var += dv * dv;
        mad += ad;
        if (ad > xmax) xmax = ad;
        if (v[i] < mn) mn = v[i];
        if (v[i] > mx) mx = v[i];
    }
    var /= d;
    double sd = sqrt(var);
    if (sd < 1e-12) sd = 1e-12;
    double d1m = 0, d1x = 0, d2m = 0, d2x = 0;
    for (int i = 0; i + 1 < d; i++) { double a = fabs(v[i + 1] - v[i]); d1m += a; if (a > d1x) d1x = a; }
    d1m /= (d - 1);
    for (int i = 0; i + 2 < d; i++) { double a = fabs(v[i + 2] - 2 * v[i + 1] + v[i]); d2m += a; if (a > d2x) d2x = a; }
    d2m /= (d - 2);
    int h = d / 2;
    double m1 = 0, m2 = 0, s1 = 0, s2 = 0;
    for (int i = 0; i < h; i++) { m1 += v[i]; s1 += v[i] * v[i]; }
    for (int i = h; i < d; i++) { m2 += v[i]; s2 += v[i] * v[i]; }
    m1 /= h;
    m2 /= (d - h);
    s1 = sqrt(s1 / h - m1 * m1);
    s2 = sqrt(s2 / (d - h) - m2 * m2);
    int zc = 0, prev = v[0] > mean;
    for (int i = 1; i < d; i++) { int cur = v[i] > mean; if (cur != prev) zc++; prev = cur; }
    double tmean = (d - 1) / 2.0, num = 0, den = 0;
    for (int i = 0; i < d; i++) { double t = i - tmean; num += (v[i] - mean) * t; den += t * t; }
    double slope = num / den;
    double rstd = 0, rmax = 0;
    for (int i = 0; i < d; i++) {
        double r = v[i] - mean - slope * (i - tmean), ar = fabs(r);
        rstd += r * r;
        if (ar > rmax) rmax = ar;
    }
    rstd = sqrt(rstd / d);
    int hi = 0, lo = 0;
    for (int i = 0; i < d; i++) {
        if (v[i] > mean + 2.5 * sd) hi++;
        if (v[i] < mean - 2.5 * sd) lo++;
    }
    double rd1a = 0, rd1b = 0, rd2a = 0, rd2b = 0;
    for (int i = 0; i < h - 1; i++) rd1a += fabs(v[i + 1] - v[i]);
    rd1a /= (h - 1);
    for (int i = h - 1; i + 1 < d; i++) rd1b += fabs(v[i + 1] - v[i]);
    rd1b /= (d - 1 - (h - 1));
    for (int i = 0; i < h - 2; i++) rd2a += fabs(v[i + 2] - 2 * v[i + 1] + v[i]);
    rd2a /= (h - 2);
    for (int i = h - 2; i + 2 < d; i++) rd2b += fabs(v[i + 2] - 2 * v[i + 1] + v[i]);
    rd2b /= (d - 2 - (h - 2));
    f[0] = mean;  f[1] = sd;   f[2] = mn;    f[3] = mx;
    f[4] = mad / d; f[5] = d1m; f[6] = d1x;  f[7] = d2m;
    f[8] = d2x;   f[9] = m1;   f[10] = m2;   f[11] = s1;
    f[12] = s2;   f[13] = (double)zc; f[14] = slope; f[15] = rstd;
    f[16] = rmax; f[17] = xmax; f[18] = (double)hi; f[19] = (double)lo;
    f[20] = rd1a; f[21] = rd1b; f[22] = rd2a; f[23] = rd2b;
    free(v);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || (nw & 3)) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, p, q;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&p, wb + 8, 4); memcpy(&q, wb + 12, 4);
    if (magic != 0x53515231 || d < 1 || d > 4096 || p < 1 || p > 1024 || q != p + (long)p * (p + 1) / 2) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    if (nw != 16 + 12L * q + 4) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + q;
    const float *w = sd + q;
    float bf;
    memcpy(&bf, wb + 16 + 12L * q, 4);
    double b = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * (size_t)p);
    if (!f) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, f);
        double s = b;
        long idx = 0;
        for (int a = 0; a < p; a++, idx++) s += w[idx] * ((f[a] - mu[idx]) / sd[idx]);
        for (int a = 0; a < p; a++)
            for (int c = a; c < p; c++, idx++)
                s += w[idx] * ((f[a] * f[c] - mu[idx]) / sd[idx]);
        put_rec(stdout, s >= 0.0 ? 1 : 0);
    }
    free(f);
    free(x);
    free(wb);
    return 0;
}
```