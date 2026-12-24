```hypothesis
Family: label-resid — a residual-feature linear scorer. train.py fits per-position mean/sd on the
training bytes, converts each window to z-scores, and computes 8 cheap null-standardized features:
max |z| (catches ±8sd spikes), mean z^2, half-window mean split (catches level shifts), max first and
second difference of z (catches spikes and frequency changes, since a frequency change raises
high-frequency energy relative to the smooth null), max |mean| over sliding 8-sample windows (shifts
anywhere in the window), z spread, and mean |first difference| (autocorrelation change). A
class-balanced L2 logistic regression (Newton, deterministic, no RNG) maps these to P(anomaly).
Why: the injected anomalies are exactly large deviations from the learned per-position null, so a
feature/rejection-score view should beat a generic per-byte linear table (label-linear) that must
learn the sinusoid structure implicitly. Cost is far lower too: ~600 bytes of weights and a few
hundred float ops per item, no 64x256 table walk. Falsification: if dev accuracy is at or below
label-linear's, the sinusoid structure carries information these residual features miss.
```

```python
"""label-resid: residual-feature linear scorer for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG, single thread)
Fits per-position mean/sd (the null), z-scores each window, extracts 8 null-standardized residual
features, and fits a class-balanced L2 logistic regression by full-batch Newton iterations.
Weights format: int32 magic 0x52534431, d, F, 0; float32 mu[d], iv[d], fmu[F], finv[F], w[F], b.
infer computes s = b + sum_k w[k]*(f[k]-fmu[k])/finv[k] and outputs 1 if s > 0 else 0."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x52534431
LAM, ITERS, WIN = 1e-3, 100, 8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X, mu, iv):
    Z = (X.astype(np.float64) - mu) * iv
    n, d = Z.shape
    half = d // 2
    dz = np.diff(Z, axis=1)
    d2 = np.diff(Z, 2, axis=1)
    wm = np.stack([np.abs(Z[:, s:s + WIN].mean(1)) for s in range(d - WIN + 1)], 1).max(1)
    return np.stack([
        np.abs(Z).max(1),
        (Z * Z).mean(1),
        np.abs(Z[:, :half].sum(1) - Z[:, half:].sum(1)) / math.sqrt(d),
        np.abs(dz).max(1) / math.sqrt(2.0),
        np.abs(d2).max(1) / math.sqrt(6.0),
        wm * math.sqrt(WIN),
        Z.std(1),
        np.abs(dz).mean(1),
    ], 1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, -1)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    mu = X.mean(0)
    sd = X.std(0)
    iv = 1.0 / np.maximum(sd, 1e-6)
    f = feats(X, mu, iv)
    F = f.shape[1]
    fmu, fsd = f.mean(0), f.std(0)
    fsd = np.where(fsd > 1e-9, fsd, 1.0)
    A = np.concatenate([(f - fmu) / fsd, np.ones((n, 1))], 1)
    npos = max(int((y == 1).sum()), 1)
    nneg = max(int((y == 0).sum()), 1)
    wgt = np.where(y == 1, n / (2.0 * npos), n / (2.0 * nneg))
    sw = wgt.sum()
    beta = np.zeros(F + 1)
    reg = np.ones(F + 1) * LAM
    reg[F] = 0.0
    for _ in range(ITERS):
        t = np.clip(A @ beta, -30.0, 30.0)
        P = 1.0 / (1.0 + np.exp(-t))
        v = wgt * P * (1.0 - P)
        grad = A.T @ (wgt * (P - y)) / sw + reg * beta
        H = (A * v[:, None]).T @ A / sw + np.diag(reg)
        step = np.linalg.solve(H, grad)
        beta -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    out = struct.pack("<4i", MAGIC, d, F, 0)
    out += mu.astype("<f4").tobytes() + iv.astype("<f4").tobytes()
    out += fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += beta[:F].astype("<f4").tobytes() + np.array([beta[F]], "<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N
 * Recomputes the same residual features as train.py (see there) from per-position null statistics
 * stored in the weights, scores s = b + sum w[k]*((f[k]-fmu[k])/finv[k]), and emits one byte:
 * 1 if s > 0 else 0. Weights: int32 magic 0x52534431, d, F, 0; f32 mu[d], iv[d], fmu[F], finv[F], w[F], b. */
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
    if (nw < 16 || hd[0] != 0x52534431) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2];
    if (d < 1 || d > 65536 || F < 1 || F > 1024 ||
        nw != 16 + 4L * (2L * d + 3L * F + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *iv = mu + d, *fmu = iv + d, *finv = fmu + F, *w = finv + F;
    double b = w[F];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *z = malloc(sizeof(double) * d);
    unsigned char ob = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double mean = 0.0;
        for (int j = 0; j < d; j++) { z[j] = ((double)xi[j] - mu[j]) * iv[j]; mean += z[j]; }
        mean /= d;
        double f0 = 0.0, f1 = 0.0, s1 = 0.0, s2 = 0.0, f3 = 0.0, f4 = 0.0, f7 = 0.0, f6 = 0.0, f5 = 0.0;
        int half = d / 2;
        for (int j = 0; j < d; j++) {
            double az = fabs(z[j]);
            if (az > f0) f0 = az;
            f1 += z[j] * z[j];
            f6 += (z[j] - mean) * (z[j] - mean);
            if (j < half) s1 += z[j]; else s2 += z[j];
            if (j >= 1) {
                double dz = z[j] - z[j - 1];
                f7 += fabs(dz);
                if (fabs(dz) > f3) f3 = fabs(dz);
                if (j >= 2) {
                    double dd = z[j] - 2.0 * z[j - 1] + z[j - 2];
                    if (fabs(dd) > f4) f4 = fabs(dd);
                }
            }
        }
        f1 /= d;
        f6 = sqrt(f6 / d);
        f2:;
        double f2v = fabs(s1 - s2) / sqrt((double)d);
        f3 /= sqrt(2.0);
        f4 /= sqrt(6.0);
        f7 = d > 1 ? f7 / (d - 1) : 0.0;
        for (int s = 0; s + 8 <= d; s++) {
            double ws = 0.0;
            for (int j = s; j < s + 8; j++) ws += z[j];
            if (fabs(ws) > f5) f5 = fabs(ws);
        }
        f5 /= sqrt(8.0);
        double fv[8]; int nm = 0;
        fv[nm++] = f0; fv[nm++] = f1; fv[nm++] = f2v; fv[nm++] = f3;
        fv[nm++] = f4; fv[nm++] = f5; fv[nm++] = f6; fv[nm++] = f7;
        double sc = b;
        for (int j = 0; j < F && j < nm; j++)
            sc += (double)w[j] * ((fv[j] - (double)fmu[j]) / (double)finv[j]);
        ob = sc > 0.0 ? 1 : 0;
        put_rec(stdout, &ob, 1);
    }
    return 0;
}
```