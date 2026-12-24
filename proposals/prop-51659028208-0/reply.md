```hypothesis
Family: feat-logistic — hand-crafted signal features per 64-sample window (level, spread, jumpiness via first differences, spike residuals from a 5-tap moving average, half-window mean/std shift, half-window zero-crossing-rate change) followed by a deterministic logistic regression.
Why: the three anomaly types are exactly what these features separate — spikes are outliers vs the local mean, level shifts show as half-window mean differences, frequency changes show as half-window zero-crossing-rate changes. Ten interpretable features on 4000 rows with a 10% positive rate should be near-linearly separable, unlike raw-byte tables that must learn sinusoid shape implicitly.
Failure mode: if dev accuracy is <= label-linear's or below ~0.95, the feature set is missing an anomaly variant (e.g. a subtle frequency change); a floating-point mismatch between numpy and C would show as train/dev divergence in the reproduce gate.
Cost: ~40 double-precision flops per feature per item, i.e. well under 1000 instructions per item — cheaper than label-linear's 64x2 table lookups plus dot products.
```
```python
"""feat-logistic: hand-crafted signal features + logistic regression for 64-sample
anomaly windows (label task, fixed-size byte items).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1)
Features (decoded y = b/255*8 - 4): mean, std, mean|d1|, max|d1|, max residual vs a
clamped 5-tap moving average, mean |residual|, |mean(y[32:])-mean(y[:32])|,
std(y[32:])-std(y[:32]), |zc(y[32:])-zc(y[:32])|, mean|d1| first half minus second half.
Weights: int32 magic 0x31464541, F; float32 mu[F], sd[F], w[F], b."""
import json, struct, sys

import numpy as np

F_SEED, EPOCHS, LR = 1, 400, 0.5
D = 64


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def smooth5(y):
    # clamped 5-tap moving average, mean over the available window (matches infer.c)
    n = y.shape[1]
    out = np.empty_like(y)
    cs = np.concatenate([np.zeros((y.shape[0], 1)), np.cumsum(y, axis=1)], axis=1)
    for i in range(n):
        lo, hi = max(0, i - 2), min(n, i + 3)
        out[:, i] = (cs[:, hi] - cs[:, lo]) / (hi - lo)
    return out


def zc(y):
    return (y[:, :-1] * y[:, 1:] < 0).sum(axis=1).astype(np.float64)


def features(X):
    y = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    d1 = np.diff(y, axis=1)
    sm = smooth5(y)
    res = y - sm
    y1, y2 = y[:, :32], y[:, 32:]
    d11, d12 = np.abs(d1[:, :31]).mean(1), np.abs(d1[:, 31:]).mean(1)
    z1, z2 = zc(y1), zc(y2)
    feats = [
        y.mean(1),
        y.std(1),
        np.abs(d1).mean(1),
        np.abs(d1).max(1),
        np.abs(res).max(1),
        np.abs(res).mean(1),
        np.abs(y2.mean(1) - y1.mean(1)),
        y2.std(1) - y1.std(1),
        np.abs(z2 - z1),
        d11 - d12,
    ]
    return np.stack(feats, axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    Z = features(X)
    mu, sd = Z.mean(0), Z.std(0)
    sd[sd == 0] = 1.0
    Zs = (Z - mu) / sd
    Zs = np.concatenate([Zs, np.ones((len(Zs), 1))], axis=1)  # bias column
    rng = np.random.default_rng(F_SEED)
    w = np.zeros(Zs.shape[1])
    n = len(Zs)
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, 256):
            idx = order[s:s + 256]
            zb, yb = Zs[idx], y[idx]
            p = 1.0 / (1.0 + np.exp(-(zb @ w)))
            g = zb.T @ (p - yb) / len(idx)
            w -= LR * g
    F = Z.shape[1]
    out = struct.pack("<2i", 0x31464541, F)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w[:F].astype("<f4").tobytes() + np.array([w[F]], "<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* feat-logistic: ./infer weights.bin in.rec N
 * Recomputes the same features as train.py on each 64-byte record, z-scores with
 * stored stats, applies w.x + b, outputs 1 if > 0 else 0.
 * Format: int32 magic 0x31464541, int32 F; float32 mu[F], sd[F], w[F], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64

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

static double ybuf[D], sm[D], d1[D - 1];

static void features(const unsigned char *x, double *z) {
    double cs[D + 1];
    cs[0] = 0.0;
    for (int i = 0; i < D; i++) {
        ybuf[i] = (double)x[i] / 255.0 * 8.0 - 4.0;
        cs[i + 1] = cs[i] + ybuf[i];
    }
    for (int i = 0; i < D; i++) {
        int lo = i - 2 < 0 ? 0 : i - 2, hi = i + 3 > D ? D : i + 3;
        sm[i] = (cs[hi] - cs[lo]) / (double)(hi - lo);
    }
    for (int i = 0; i < D - 1; i++) d1[i] = ybuf[i + 1] - ybuf[i];
    double mean = cs[D] / D, m2 = 0, mad = 0, rmax = 0, rmad = 0;
    for (int i = 0; i < D; i++) {
        double dv = ybuf[i] - mean;
        m2 += dv * dv;
        double r = fabs(ybuf[i] - sm[i]);
        if (r > rmax) rmax = r;
        rmad += r;
    }
    double sdv = sqrt(m2 / D);
    double d1m1 = 0, d1m2 = 0, d1max = 0;
    for (int i = 0; i < D - 1; i++) {
        double a = fabs(d1[i]);
        if (a > d1max) d1max = a;
        if (i < 31) d1m1 += a; else d1m2 += a;
    }
    double m1 = 0, m2h = 0, v1 = 0, v2 = 0;
    int z1 = 0, z2 = 0;
    for (int i = 0; i < D; i++) {
        if (i < 32) { m1 += ybuf[i]; v1 += ybuf[i] * ybuf[i]; }
        else { m2h += ybuf[i]; v2 += ybuf[i] * ybuf[i]; }
    }
    for (int i = 0; i < 31; i++) {
        if (ybuf[i] * ybuf[i + 1] < 0) z1++;
        if (ybuf[i + 32] * ybuf[i + 33] < 0) z2++;
    }
    z[0] = mean;
    z[1] = sdv;
    z[2] = 0.0;
    for (int i = 0; i < D - 1; i++) z[2] += fabs(d1[i]);
    z[2] /= (D - 1);
    z[3] = d1max;
    z[4] = rmax;
    z[5] = rmad / D;
    z[6] = fabs(m2h / 32.0 - m1 / 32.0);
    z[7] = sqrt(v2 / 32.0 - (m2h / 32.0) * (m2h / 32.0)) -
           sqrt(v1 / 32.0 - (m1 / 32.0) * (m1 / 32.0));
    z[8] = (double)(z2 > z1 ? z2 - z1 : z1 - z2);
    z[9] = d1m1 / 31.0 - d1m2 / 32.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 8 || hd[0] != 0x31464541) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t F = hd[1];
    if (F < 1 || F > 1024 || nw != 8 + 4L * (3 * F + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 2), *sd = mu + F, *w = sd + F;
    float bias = w[F];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double z[1024];
    unsigned char out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, z);
        double s = bias;
        for (int j = 0; j < F; j++) s += w[j] * ((z[j] - (double)mu[j]) / (double)sd[j]);
        out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```