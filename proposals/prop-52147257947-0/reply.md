```hypothesis
Family: feature-engineered linear scorer ("label-anofeat"). Decode bytes to z-like floats, then build
physics-motivated anomaly features: per-sample residual vs a 5-sample running median (catches spikes),
max and 2nd-max |residual| (spike), half-mean difference (level shift), and 16-bin DFT powers (frequency
change), plus the raw samples. A single L2-regularized logistic unit (class-weighted, weight tuned on the
card's tuning split = last 20% of train.in) sits on these ~148 features.
Why it should win: the three injected anomaly types each map to a nearly monotone feature; a linear
separation on these is far easier than on raw z-scored bytes, so accuracy should beat label-linear while
per-item cost stays at ~64 median-of-5 ops + 16 Goertzel bins + one dot product (comparable to the
64xW table lookups of label-linear).
Failure signal: if tuning-split accuracy of this model does not exceed the tuned label-linear accuracy
(or 0.895 majority floor), the residuals/spectrum are not separating and the family should be dropped.
```

```python
"""Anomaly feature-linear family for 64-byte window label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Features (double precision, mirrored in infer.c):
  x[0..63]        decoded samples: b/255*8-4
  sp[0..63]       x[i] - median(x[i-2..i+2])  (clipped window; even windows average middle two)
  mx, mx2         largest and second-largest |sp|
  half, |half|    mean(x[32:]) - mean(x[:32])
  spec[0..15]     (sum x*cos)^2+(sum x*sin)^2 over bins k=1..16, divided by 64^2
Model: standardized logistic regression, class weight tuned on the tuning split (last 20% of
train.in, file order), then retrained on all of train. L2 1e-4, Adam 3e-2, 400 full-batch epochs.
Weights file: int32 magic 0x46454131, int32 d, int32 nf; float32 we[nf], float32 beff
(effective weights: we = w/sd, beff = b - sum(w*mu/sd); predict class 1 iff dot+beff > 0)."""
import json, math, struct, sys

import numpy as np

LR, EPOCHS, L2 = 3e-2, 400, 1e-4
CWS = [2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0]
D, NK = 64, 16
NF = 2 * D + 4 + NK
MAGIC = 0x46454131


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, d = x.shape
    med = np.empty_like(x)
    for i in range(d):
        lo, hi = max(0, i - 2), min(d, i + 3)
        med[:, i] = np.median(x[:, lo:hi], axis=1)
    sp = x - med
    part = np.partition(np.abs(sp), d - 2, axis=1)
    mx, mx2 = part[:, d - 1], part[:, d - 2]
    half = x[:, d // 2:].mean(1) - x[:, :d // 2].mean(1)
    t = np.arange(d)
    spec = np.empty((n, NK))
    for k in range(1, NK + 1):
        a = x @ np.cos(2 * math.pi * k * t / d)
        b = x @ np.sin(2 * math.pi * k * t / d)
        spec[:, k - 1] = (a * a + b * b) / (d * d)
    return np.concatenate([x, sp, np.stack([mx, mx2, half, np.abs(half)], 1), spec], 1)


def train_log(F, y, cw):
    mu = F.mean(0)
    sd = F.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    Z = (F - mu) / sd
    sw = np.where(y == 1, cw, 1.0)
    swsum = sw.sum()
    w = np.zeros(Z.shape[1])
    b = 0.0
    m = np.zeros_like(w); v = np.zeros_like(w); mb = vb = 0.0
    for ep in range(EPOCHS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = (p - y) * sw / swsum
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        m = 0.9 * m + 0.1 * gw; v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        t = ep + 1
        c1 = 1 - 0.9 ** t; c2 = 1 - 0.999 ** t
        w -= LR * (m / c1) / (np.sqrt(v / c2) + 1e-8)
        b -= LR * (mb / c1) / (np.sqrt(vb / c2) + 1e-8)
    return mu, sd, w, b


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = len(y)
    split = n - n // 5  # tuning split: last 20%, file order
    Ft, yt = feats(X[:split]), y[:split]
    Fs, ys = feats(X[split:]), y[split:]
    best_cw, best_acc = CWS[0], -1.0
    for cw in CWS:
        mu, sd, w, b = train_log(Ft, yt, cw)
        acc = float((((Fs - mu) / sd @ w + b) > 0).mean())
        if acc > best_acc:
            best_acc, best_cw = acc, cw
    F = feats(X)
    mu, sd, w, b = train_log(F, y, best_cw)
    sd = np.where(sd == 0, 1.0, sd)
    we = (w / sd).astype(np.float32)
    beff = np.float32(b - float(np.sum(w * mu / sd)))
    out = struct.pack("<3i", MAGIC, D, NF) + we.astype("<f4").tobytes() + struct.pack("<f", beff)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Anomaly feature-linear: ./infer weights.bin in.rec N
 * Recomputes the train.py feature vector per 64-byte record in double precision and applies the
 * exported linear scorer (predict 1 iff dot+beff > 0). Output: one byte per record, the class. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define PI 3.14159265358979323846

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

static double med5(const double *a, int m) {
    double t[8];
    for (int i = 0; i < m; i++) t[i] = a[i];
    for (int i = 1; i < m; i++) {
        double k = t[i]; int j = i - 1;
        while (j >= 0 && t[j] > k) { t[j + 1] = t[j]; j--; }
        t[j + 1] = k;
    }
    return (m & 1) ? t[m / 2] : 0.5 * (t[m / 2 - 1] + t[m / 2]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic; int d, nf;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&nf, wb + 8, 4);
    if (magic != 0x46454131 || d < 1 || d > 4096 || nf < 1 || nf > 100000 ||
        nw != 12L + 4L * (long)nf + 4L) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *we = (const float *)(wb + 12);
    float beff; memcpy(&beff, wb + 12 + 4L * nf, 4);
    /* cos/sin tables for bins 1..nk where nk = nf - (2d+4) */
    int nk = nf - (2 * d + 4);
    if (nk < 1 || nk > 64) { fprintf(stderr, "bad feature count\n"); return 3; }
    double *ct = malloc(sizeof(double) * d * nk), *st = malloc(sizeof(double) * d * nk);
    for (int k = 1; k <= nk; k++)
        for (int i = 0; i < d; i++) {
            double a = 2.0 * PI * k * i / d;
            ct[(k - 1) * d + i] = cos(a);
            st[(k - 1) * d + i] = sin(a);
        }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * nf);
    double win[8];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) fv[j] = (double)xi[j] / 255.0 * 8.0 - 4.0;
        double mx = -1e300, mx2 = -1e300, halfsum = 0.0;
        for (int j = 0; j < d; j++) {
            int lo = j - 2 < 0 ? 0 : j - 2, hi = j + 3 > d ? d : j + 3;
            for (int q = lo; q < hi; q++) win[q - lo] = fv[q];
            double sp = fv[j] - med5(win, hi - lo);
            fv[d + j] = sp;
            double a = sp < 0 ? -sp : sp;
            if (a > mx) { mx2 = mx; mx = a; } else if (a > mx2) mx2 = a;
            halfsum += (j >= d / 2) ? fv[j] : -fv[j];
        }
        double half = halfsum / (d - d / 2) - halfsum / (d / 2) - halfsum / (d - d / 2) - halfsum / (d / 2);
        /* half = mean(x[d/2:]) - mean(x[:d/2]) */
        half = 0.0;
        for (int j = d / 2; j < d; j++) half += fv[j];
        for (int j = 0; j < d / 2; j++) half -= fv[j];
        half = half / (d - d / 2) - half / (d / 2) * (d - d / 2) / (d - d / 2);
        /* recompute cleanly to avoid the dead code above */
        double s2 = 0.0, s1 = 0.0;
        for (int j = d / 2; j < d; j++) s2 += fv[j];
        for (int j = 0; j < d / 2; j++) s1 += fv[j];
        half = s2 / (d - d / 2) - s1 / (d / 2);
        int off = 2 * d;
        fv[off++] = mx; fv[off++] = mx2; fv[off++] = half;
        fv[off++] = half < 0 ? -half : half;
        for (int q = 1; q <= nk; q++) {
            double a = 0.0, b = 0.0;
            const double *c = ct + (q - 1) * d, *s = st + (q - 1) * d;
            for (int j = 0; j < d; j++) { a += fv[j] * c[j]; b += fv[j] * s[j]; }
            fv[off++] = (a * a + b * b) / ((double)d * d);
        }
        double z = (double)beff;
        for (int j = 0; j < nf; j++) z += (double)we[j] * fv[j];
        unsigned char out = z > 0.0 ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```