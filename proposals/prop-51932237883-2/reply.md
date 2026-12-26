```hypothesis
Family: label-sigfeat — handcrafted signal-shape features (max curvature, max first difference,
best level-shift split, per-half spectral magnitude differences, full-window DFT magnitudes)
fed to a class-balanced L2 logistic regression with an accuracy-tuned decision threshold.
Why: the three anomaly types (spike, level shift, frequency change) are by construction local
shape/spectral events on a smooth sinusoid; a byte-table linear model must learn them implicitly
per byte position, while these 27 features target each mechanism directly and are cheap to
compute (a few thousand flops per item, no byte tables). The threshold is tuned only on the
card's tuning split (last 20% of train.in by file order), then the final model is retrained on
all of train, as the contract requires. Falsification: if dev accuracy does not exceed
label-linear's (~0.90 majority-anchored level) or costs more per item than the table model,
the feature hypothesis is wrong for this generator.
```

```python
"""label-sigfeat: signal-shape features + balanced logistic regression for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no randomness)
Features (all computed from the 64 decoded samples v = byte*8/255 - 4):
  0  max_t |2v_t - v_{t-1} - v_{t+1}|            (spike detector)
  1  max_t |v_{t+1} - v_t|                        (step/roughness)
  2  max split m in {8,12,...,56} |mean(v[m:]) - mean(v[:m])|   (level shift)
  3..10  |A1_k - A2_k|, DFT magnitudes of first/last 32 samples, k=1..8 (frequency change)
 11..26  full-window DFT magnitudes sqrt((Re^2+Im^2)/64), k=1..16 (spectral shape)
Model: standardized features, logistic regression (class weight BAL on positives), full-batch
gradient descent, L2. Threshold tuned for accuracy on the tuning split (last 20% of train.in,
file order), then retrained on all of train. Weights format: int32 magic 0x53474631 ("SGF1"),
F, C, 0; then float32 mu[F], sd[F], w[F] (class-1 weights), b, thr."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x53474631
F, FH, FF = 27, 8, 16
ITERS, LR0, L2, BAL = 3000, 0.2, 1e-3, 3.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, L = V.shape
    out = np.empty((n, F))
    out[:, 0] = np.abs(2.0 * V[:, 1:-1] - V[:, :-2] - V[:, 2:]).max(axis=1)
    out[:, 1] = np.abs(np.diff(V, axis=1)).max(axis=1)
    best = np.zeros(n)
    for m in range(8, 57, 4):
        best = np.maximum(best, np.abs(V[:, m:].mean(axis=1) - V[:, :m].mean(axis=1)))
    out[:, 2] = best
    th = 2.0 * math.pi * np.arange(1, FH + 1)[:, None] * np.arange(32)[None, :] / 32.0
    ch, sh = np.cos(th), np.sin(th)
    A1 = np.hypot(V[:, :32] @ ch.T, V[:, :32] @ sh.T)
    A2 = np.hypot(V[:, 32:] @ ch.T, V[:, 32:] @ sh.T)
    out[:, 3:3 + FH] = np.abs(A1 - A2)
    tf = 2.0 * math.pi * np.arange(1, FF + 1)[:, None] * np.arange(L)[None, :] / float(L)
    out[:, 3 + FH:] = np.hypot(V @ np.cos(tf).T, V @ np.sin(tf).T) / 8.0
    return out


def fit(Fx, y):
    n, d = Fx.shape
    w = np.zeros(d)
    b = 0.0
    y01 = (y == 1).astype(np.float64)
    cw = np.where(y01 > 0, BAL, 1.0)
    for it in range(ITERS):
        z = np.clip(Fx @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        g = cw * (p - y01)
        w -= (LR0 * (Fx.T @ g / n + L2 * w))
        b -= LR0 * g.mean()
    return w, b


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    ns = n - n // 5  # tuning split = last 20% by file order
    Ft = feats(X[:ns])
    yt = y[:ns]
    mu, sd = Ft.mean(0), Ft.std(0)
    sd[sd == 0] = 1.0
    Zt = (Ft - mu) / sd
    w, b = fit(Zt, yt)
    p = 1.0 / (1.0 + np.exp(-(Zt @ w + b)))
    thr, acc = 0.5, -1.0
    for t in np.arange(0.02, 0.99, 0.01):
        a = ((p >= t) == (yt == 1)).mean()
        if a > acc:
            acc, thr = a, float(t)
    # final fit on all of train with the chosen threshold
    Fall = feats(X)
    mu, sd = Fall.mean(0), Fall.std(0)
    sd[sd == 0] = 1.0
    w, b = fit((Fall - mu) / sd, y)
    out = struct.pack("<4i", MAGIC, F, 2, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<2f", b, thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfeat: ./infer weights.bin in.rec N
 * Reads weights.bin (magic "SGF1": int32 magic, F, C, 0; then float32 mu[F], sd[F], w[F], b, thr),
 * recomputes the 27 signal-shape features per 64-byte record in double, and outputs one byte
 * (1 = P(anomaly | features) >= thr). C11, libc/libm only. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F  27
#define FH 8
#define FF 16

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

static float getf(const unsigned char *p) {
    uint32_t u = p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
    float f; memcpy(&f, &u, 4); return f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (int32_t)wb[3] << 24;
    int d = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    int C = wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24;
    if (magic != 0x53474631 || d != F || C != 2 || nw != 16 + 4L * (3 * F + 2)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const unsigned char *p = wb + 16;
    double mu[F], sd[F], w[F], b = getf(p + 12 * F), thr = getf(p + 12 * F + 4);
    for (int j = 0; j < F; j++) { mu[j] = getf(p + 4 * j); sd[j] = getf(p + 4 * (F + j)); }
    for (int j = 0; j < F; j++) w[j] = getf(p + 4 * (2 * F + j));
    free(wb);
    if (N) { unsigned char *t = slurp(argv[2], &nx); free(t); }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double v[64], f[F];
        for (int t = 0; t < 64; t++) v[t] = xi[t] * (8.0 / 255.0) - 4.0;
        double m = 0.0;
        for (int t = 1; t < 63; t++) {
            double c = fabs(2.0 * v[t] - v[t - 1] - v[t + 1]);
            if (c > m) m = c;
        }
        f[0] = m;
        m = 0.0;
        for (int t = 0; t < 63; t++) {
            double c = fabs(v[t + 1] - v[t]);
            if (c > m) m = c;
        }
        f[1] = m;
        m = 0.0;
        for (int s = 8; s <= 56; s += 4) {
            double s1 = 0.0, s2 = 0.0;
            for (int t = 0; t < s; t++) s1 += v[t];
            for (int t = s; t < 64; t++) s2 += v[t];
            double c = fabs(s2 / (64 - s) - s1 / s);
            if (c > m) m = c;
        }
        f[2] = m;
        for (int kk = 1; kk <= FH; kk++) {
            double re1 = 0, im1 = 0, re2 = 0, im2 = 0;
            for (int t = 0; t < 32; t++) {
                double a = 2.0 * M_PI * kk * t / 32.0, co = cos(a), si = sin(a);
                re1 += v[t] * co; im1 += v[t] * si;
                re2 += v[32 + t] * co; im2 += v[32 + t] * si;
            }
            f[2 + kk] = fabs(hypot(re1, im1) - hypot(re2, im2));
        }
        for (int kk = 1; kk <= FF; kk++) {
            double re = 0, im = 0;
            for (int t = 0; t < 64; t++) {
                double a = 2.0 * M_PI * kk * t / 64.0;
                re += v[t] * cos(a); im += v[t] * sin(a);
            }
            f[2 + FH + kk - 1] = hypot(re, im) / 8.0;
        }
        double z = b;
        for (int j = 0; j < F; j++) z += w[j] * ((f[j] - mu[j]) / sd[j]);
        double pr = 1.0 / (1.0 + exp(-z));
        out = pr >= thr ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    free(x);
    return 0;
}
```