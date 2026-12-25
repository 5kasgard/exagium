```hypothesis
Family: label-specres — a hand-crafted "residual + spectrum" feature map fed to a multinomial logistic head.
Idea: the three anomaly types have compact signatures in temporal-derivative and Fourier features: injected
spikes show up as extreme first/second differences and large deviation from a 3-point smoothed trace; level
shifts move the window mean; frequency changes change the ratio of low-order DFT magnitudes. A 17-dim
standardized feature vector with a linear head should capture these invariances better than 64 raw z-scored
bytes (label-linear must learn them from scratch), while inference costs ~1k multiply-adds per item instead
of 64 table lookups × classes plus training-time tables — cheaper per item and likely higher dev accuracy.
Training is closed-form-free but tiny (4000×17), full-batch Adam with class weighting for the 10/90 imbalance,
fully deterministic, no RNG. Disconfirming result: dev accuracy at or below label-linear's (i.e. the features
lose information the raw bytes carried, e.g. phase/amplitude interactions the linear model exploited) with no
per-item cost win; then the family should be dropped.
```

```python
"""label-specres: spectral + temporal-residual features -> multinomial logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features per window (denormalized x = b*8/255 - 4): mean, std, max|d1|, max|d2|, max|x - smooth3|,
max, min, |DFT k|/n for k=1..8, |DFT2|/|DFT1|, |DFT3|/|DFT1|. Standardized with train stats.
Weights: int32 magic 0x52465331, F, C, n; float32 mu[F], inv[F], w[F*C], b[C]."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x52465331
STEPS, LR, L2, EPS = 4000, 0.2, 1e-3, 1e-12


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    n = X.shape[1]
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    t = np.arange(n)
    d1 = np.abs(np.diff(x, axis=1)).max(axis=1)
    d2 = np.abs(np.diff(x, 2, axis=1)).max(axis=1)
    xp = np.pad(x, ((0, 0), (1, 1)), mode="edge")
    sm = (xp[:, :-2] + xp[:, 1:-1] + xp[:, 2:]) / 3.0
    resmax = np.abs(x - sm).max(axis=1)
    mags = []
    for k in range(1, 9):
        a = x @ np.cos(2 * np.pi * k * t / n)
        b = x @ np.sin(2 * np.pi * k * t / n)
        mags.append(np.hypot(a, b) / n)
    m = np.stack(mags, axis=1)
    F = [x.mean(1), x.std(1), d1, d2, resmax, x.max(1), x.min(1)]
    F += [m[:, i] for i in range(8)]
    F += [m[:, 1] / (m[:, 0] + EPS), m[:, 2] / (m[:, 0] + EPS)]
    return np.stack(F, axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = int(json.load(open(sys.argv[1]))["classes"])
    n, Fd = X.shape[0], 17
    Z = features(X)
    mu = Z.mean(0)
    sd = Z.std(0)
    inv = 1.0 / np.maximum(sd, 1e-8)
    Zs = (Z - mu) * inv
    W = np.zeros((Fd, C))
    b = np.zeros(C)
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    cw = n / (2.0 * np.maximum(cnt, 1.0))
    sw = cw[y]
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, STEPS + 1):
        s = Zs @ W + b
        s -= s.max(1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(1, keepdims=True)
        P[np.arange(n), y] -= 1.0
        P *= sw[:, None]
        gW = Zs.T @ P / n + L2 * W
        gb = P.sum(0) / n
        for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, Fd, C, X.shape[1])
    out += mu.astype("<f4").tobytes() + inv.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-specres inference: ./infer weights.bin in.rec N
 * Recomputes the 17 spectral/temporal features per 64-byte window and applies a linear head.
 * Weights: int32 magic 0x52465331, F, C, n; float32 mu[F], inv[F], w[F*C], b[C]. Output: 1 byte class. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x52465331) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2], n = hd[3];
    if (F != 17 || C < 1 || C > 256 || n < 3 ||
        nw != 16 + 4L * (2 * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *inv = mu + F;
    const float *W = inv + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    /* precompute DFT basis once */
    double *cs = malloc(sizeof(double) * 8 * (size_t)n), *sn = malloc(sizeof(double) * 8 * (size_t)n);
    for (int k = 1; k <= 8; k++)
        for (int t = 0; t < n; t++) {
            cs[(k - 1) * n + t] = cos(2.0 * M_PI * k * t / n);
            sn[(k - 1) * n + t] = sin(2.0 * M_PI * k * t / n);
        }
    double *z = malloc(sizeof(double) * F);
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != n) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, n); return 3; }
        double mean = 0, m2 = 0, d1max = 0, d2max = 0, resmax = 0, mx = -1e30, mn = 1e30;
        for (int t = 0; t < n; t++) {
            double v = xi[t] * (8.0 / 255.0) - 4.0;
            mean += v; if (v > mx) mx = v; if (v < mn) mn = v;
        }
        mean /= n;
        for (int t = 0; t < n; t++) {
            double v = xi[t] * (8.0 / 255.0) - 4.0, d = v - mean;
            m2 += d * d;
            if (t + 1 < n) {
                double v2 = xi[t + 1] * (8.0 / 255.0) - 4.0, a = fabs(v2 - v);
                if (a > d1max) d1max = a;
                if (t + 2 < n) {
                    double v3 = xi[t + 2] * (8.0 / 255.0) - 4.0, a2 = fabs(v3 - 2.0 * v2 + v);
                    if (a2 > d2max) d2max = a2;
                }
            }
            double sm = (xi[t == 0 ? 0 : t - 1] + xi[t] + xi[t == n - 1 ? n - 1 : t + 1]) / 3.0 *
                        (8.0 / 255.0) - 4.0;
            double r = fabs(v - sm);
            if (r > resmax) resmax = r;
        }
        double sd = sqrt(m2 / n);
        double m1 = 0, mg[8];
        for (int kk = 1; kk <= 8; kk++) {
            double a = 0, c = 0;
            for (int t = 0; t < n; t++) {
                double v = xi[t] * (8.0 / 255.0) - 4.0;
                a += v * cs[(kk - 1) * n + t];
                c += v * sn[(kk - 1) * n + t];
            }
            mg[kk - 1] = sqrt(a * a + c * c) / n;
            if (kk == 1) m1 = mg[0] + 1e-12;
        }
        double f[17] = {mean, sd, d1max, d2max, resmax, mx, mn,
                        mg[0], mg[1], mg[2], mg[3], mg[4], mg[5], mg[6], mg[7],
                        mg[1] / m1, mg[2] / m1};
        for (int j = 0; j < F; j++) z[j] = (f[j] - (double)mu[j]) * (double)inv[j];
        for (int c = 0; c < C; c++) {
            double s = (double)b[c];
            for (int j = 0; j < F; j++) s += z[j] * (double)W[(long)j * C + c];
            sc[c] = (float)s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```