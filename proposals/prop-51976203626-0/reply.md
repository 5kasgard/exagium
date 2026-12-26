```hypothesis
Family: label-anofeat — handcrafted signal-shape features + standardized logistic head.
The three injected anomaly types are simple, structured departures from a smooth noisy sinusoid:
spikes (large per-sample z-scores / first differences), level shifts (first-half vs second-half mean
of residuals), frequency changes (energy shifts across the 64-point DFT). Raw-byte linear models
must learn these position- and phase-dependent patterns from scratch with only 4000 examples;
explicit features make them phase-invariant and linearly separable, so a small logistic head
(22 features, plus stored per-position mean/sd) should beat label-linear at far lower inference
cost (one 22-dim dot product vs 64x256 table lookups). If dev accuracy is not above label-linear
(or not equal with fewer instructions/item), the feature set does not capture the anomaly modes
and the family fails.
```

```python
"""label-anofeat: handcrafted anomaly-shape features + logistic head for 64-byte ordinal windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, stdlib+numpy)
Features per window (decoded x = b/255*8 - 4): mean, std, min, max, max|z|, mean|z| (z vs stored
per-position mu/sd), left/right residual means and their gap, mean/max |first difference|,
lag-1 autocorr, zero-crossing rate, high/total spectral ratio, DFT magnitudes k=1..8.
Weights: int32 magic 0x414E4631, d, P; float32 mu[d], sd[d], fmu[P], fsd[P], w[P], b."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, EPOCHS = 1, 0.05, 1e-3, 400


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X, mu, sd):
    n, d = X.shape
    z = (X - mu) / sd
    dx = np.diff(X, axis=1)
    mx = X.mean(axis=1, keepdims=True)
    xc = X - mx
    zc = (np.diff(np.signbit(xc), axis=1)).sum(axis=1)
    var = (xc ** 2).sum(axis=1) / d
    lag1 = (xc[:, :-1] * xc[:, 1:]).sum(axis=1) / (np.maximum(var, 1e-12) * (d - 1))
    j = np.arange(d)
    ang = -2.0 * math.pi * j / d
    mags = []
    for k in range(1, 9):
        c = np.cos(ang * k); s = np.sin(ang * k)
        mags.append(np.abs(X @ c + 1j * (X @ s)) / (d / 2.0))
    mags = np.stack(mags, axis=1)
    angall = -2.0 * math.pi * np.outer(j, np.arange(1, 33)) / d
    E = (X @ np.cos(angall)) ** 2 + (X @ np.sin(angall)) ** 2
    ratio = E[:, 8:].sum(axis=1) / (E.sum(axis=1) + 1e-12)
    zl, zr = z[:, :d // 2].mean(axis=1), z[:, d // 2:].mean(axis=1)
    F = np.column_stack([
        X.mean(axis=1), X.std(axis=1), X.min(axis=1), X.max(axis=1),
        np.abs(z).max(axis=1), np.abs(z).mean(axis=1), zl, zr, np.abs(zl - zr),
        np.abs(dx).mean(axis=1), np.abs(dx).max(axis=1), lag1, zc / (d - 1.0), ratio, mags,
    ])
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = Xb.astype(np.float64) / 255.0 * 8.0 - 4.0
    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0), 1e-6)
    F = features(X, mu, sd)
    fmu, fsd = F.mean(axis=0), np.maximum(F.std(axis=0), 1e-6)
    Z = (F - fmu) / fsd
    n, P = Z.shape
    Z = np.column_stack([Z, np.ones(n)])
    w = np.zeros(P + 1)
    m = np.zeros_like(w); v = np.zeros_like(w)
    cw = np.where(y == 1, n / (2.0 * max((y == 1).sum(), 1)), n / (2.0 * max((y == 0).sum(), 1)))
    for t in range(1, EPOCHS + 1):
        s = np.clip(Z @ w, -30, 30)
        p = 1.0 / (1.0 + np.exp(-s))
        g = (Z * (cw * (p - y))[:, None]).mean(axis=0)
        g[:-1] += L2 * w[:-1]
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", 0x414E4631, d, P)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the same handcrafted features as train.py (double precision) and applies the
 * exported standardized logistic head. Output record: one byte, the class (p >= 0.5 -> 1).
 * Format: int32 magic 0x414E4631, d, P; float32 mu[d], sd[d], fmu[P], fsd[P], w[P+1]. */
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
    if (nw < 12 || hd[0] != 0x414E4631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], P = hd[2];
    if (d < 2 || P < 1 || nw != 12 + 4L * (2L * d + 2L * P + P + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 3), *sd = mu + d, *fmu = sd + d, *fsd = fmu + P, *w = fsd + P;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *xs = malloc(sizeof(double) * d), *z = malloc(sizeof(double) * d);
    double *ang = malloc(sizeof(double) * d), *cs = malloc(sizeof(double) * 32), *sn = malloc(sizeof(double) * 32);
    double *F = malloc(sizeof(double) * P);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double mean = 0, m2 = 0, mn = 1e9, mx = -1e9, maz = 0, mazm = 0, zl = 0, zr = 0;
        double madx = 0, madx2 = 0, lag = 0, zc = 0, Elo = 0, Ehi = 0;
        for (int j = 0; j < d; j++) xs[j] = (double)xi[j] / 255.0 * 8.0 - 4.0;
        for (int j = 0; j < d; j++) mean += xs[j];
        mean /= d;
        for (int j = 0; j < d; j++) { double e = xs[j] - mean; m2 += e * e; if (xs[j] < mn) mn = xs[j]; if (xs[j] > mx) mx = xs[j]; }
        double std = sqrt(m2 / d);
        for (int j = 0; j < d; j++) {
            z[j] = (xs[j] - mu[j]) / sd[j];
            double az = fabs(z[j]); mazm += az; if (az > maz) maz = az;
            if (j < d / 2) zl += z[j]; else zr += z[j];
        }
        mazm /= d; zl /= (d / 2.0); zr /= (d / 2.0);
        for (int j = 0; j + 1 < d; j++) {
            double dx = xs[j + 1] - xs[j], a = fabs(dx);
            madx += a; if (a > madx2) madx2 = a;
            lag += (xs[j] - mean) * (xs[j + 1] - mean);
            if ((xs[j] >= mean) != (xs[j + 1] >= mean)) zc += 1.0;
        }
        madx /= (d - 1.0); lag /= (m2 > 1e-12 ? (m2 / d) * (d - 1.0) : 1e-12);
        for (int kk = 1; kk <= 32; kk++) {
            double c = 0, s = 0;
            for (int j = 0; j < d; j++) {
                double a = -2.0 * M_PI * (double)j * (double)kk / (double)d;
                c += xs[j] * cos(a); s += xs[j] * sin(a);
            }
            double e = c * c + s * s;
            if (kk <= 8) Elo += e; else Ehi += e;
            if (kk <= 8) F[13 + kk - 1] = sqrt(e) / (d / 2.0);
        }
        F[0] = mean; F[1] = std; F[2] = mn; F[3] = mx; F[4] = maz; F[5] = mazm;
        F[6] = zl; F[7] = zr; F[8] = fabs(zl - zr); F[9] = madx; F[10] = madx2;
        F[11] = lag; F[12] = zc / (d - 1.0); F[13] = Ehi / (Elo + Ehi + 1e-12);
        double s = w[P];
        for (int p = 0; p < P; p++) s += w[p] * ((F[p] - fmu[p]) / fsd[p]);
        if (s > 30) s = 30; if (s < -30) s = -30;
        double pr = 1.0 / (1.0 + exp(-s));
        unsigned char out = pr >= 0.5 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```