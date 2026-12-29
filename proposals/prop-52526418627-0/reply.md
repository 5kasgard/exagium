```hypothesis
Family: feat-lin-anomaly ("resfeat-lin2"): a hand-crafted robust-residual feature extractor (moving-average
residuals, first differences, half-window mean shift, zero-crossing asymmetry, second-largest residual, half-window
lag-1 autocorrelation gap) feeding a plain L2 logistic regression. The three injected anomaly types (spike, level
shift, frequency change) each leave a direct trace in one or two of these statistics at noise sd ~2 vs injection
~8-16, so a linear separator on them should beat the raw-byte table (label-linear) while costing ~50x fewer
instructions per item (8 scalar features instead of a 64x256 table walk). Failure mode: if the features do not
separate frequency-change windows from clean sinusoids, dev accuracy will stall near the majority floor + a few
points, which would show the residual features miss that anomaly type.
```

```python
"""feat-lin-anomaly: robust residual features + logistic regression for the anomaly card.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Weights: int32 magic 0x52464C31, F, 0, 0; then float32 mu[F], sd[F], w[F], bias (1 float)."""
import json, struct, sys

import numpy as np

SEED, LR, L2, STEPS = 1, 0.05, 1e-3, 4000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = X.astype(np.float64)
    x = X * (8.0 / 255.0) - 4.0
    n = x.shape[0]
    # moving average, radius 4, edges clipped (via edge-padded cumsum)
    xp = np.concatenate([np.repeat(x[:, :1], 4, axis=1), x, np.repeat(x[:, -1:], 4, axis=1)], axis=1)
    cs = np.zeros((n, xp.shape[1] + 1))
    cs[:, 1:] = np.cumsum(xp, axis=1)
    m = (cs[:, 9:] - cs[:, :-9]) / 9.0
    r = x - m
    ar = np.abs(r)
    d = x[:, 1:] - x[:, :-1]
    f1 = ar.max(axis=1)
    f2 = (r * r).mean(axis=1)
    f3 = np.abs(d).max(axis=1)
    f4 = (d * d).mean(axis=1)
    f5 = np.abs(x[:, 32:].mean(axis=1) - x[:, :32].mean(axis=1))
    s = x >= x.mean(axis=1, keepdims=True)
    zc0 = np.abs(np.diff(s[:, :32].astype(np.int64))).sum(axis=1)
    zc1 = np.abs(np.diff(s[:, 32:].astype(np.int64))).sum(axis=1)
    f6 = np.abs(zc0 - zc1).astype(np.float64)

    def ac(h):
        hc = h - h.mean(axis=1, keepdims=True)
        return (hc[:, :-1] * hc[:, 1:]).sum(axis=1) / ((hc * hc).sum(axis=1) + 1e-12)

    f7 = np.take_along_axis(ar, np.argsort(ar, axis=1)[:, -2:-1], axis=1)[:, 0]
    f8 = np.abs(ac(x[:, :32]) - ac(x[:, 32:]))
    return np.stack([f1, f2, f3, f4, f5, f6, f7, f8], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd = np.maximum(sd, 1e-8)
    Z = (F - mu) / sd
    Z = np.concatenate([Z, np.ones((Z.shape[0], 1))], axis=1)
    w = np.zeros(Z.shape[1])
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -60, 60)))
        g = Z.T @ (p - y) / len(y) + L2 * np.concatenate([w[:-1], np.zeros(1)])
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    wb, bias = w[:-1], w[-1]
    out = struct.pack("<4i", 0x52464C31, 8, 0, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += wb.astype("<f4").tobytes() + struct.pack("<f", bias)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-lin-anomaly: ./infer weights.bin in.rec N
 * Reads the same 8 robust-residual features as train.py, standardizes with stored mu/sd,
 * applies a stored linear score; output byte = 1 if score > 0 else 0.
 * Weights: int32 magic 0x52464C31, F, 0, 0; float32 mu[F], sd[F], w[F], bias. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 8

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

static double x[64], m[64], r[64], ar[64], d[63];

static void features(const unsigned char *b, double *f) {
    double mu = 0.0;
    for (int i = 0; i < 64; i++) { x[i] = b[i] * (8.0 / 255.0) - 4.0; mu += x[i]; }
    mu /= 64.0;
    for (int i = 0; i < 64; i++) {
        int lo = i - 4 < 0 ? 0 : i - 4, hi = i + 4 > 63 ? 63 : i + 4;
        double s = 0.0;
        for (int j = lo; j <= hi; j++) s += x[j];
        m[i] = s / (double)(hi - lo + 1);
        r[i] = x[i] - m[i];
        ar[i] = r[i] > 0 ? r[i] : -r[i];
    }
    for (int i = 0; i < 63; i++) d[i] = x[i + 1] - x[i];
    double f1 = 0, f2 = 0, f3 = 0, f4 = 0, f7a = 0, f7b = 0;
    for (int i = 0; i < 64; i++) { if (ar[i] > f1) f1 = ar[i]; f2 += r[i] * r[i]; }
    f2 /= 64.0;
    for (int i = 0; i < 63; i++) { double a = d[i] > 0 ? d[i] : -d[i]; if (a > f3) f3 = a; f4 += d[i] * d[i]; }
    f4 /= 63.0;
    double ml = 0, mr = 0;
    for (int i = 0; i < 32; i++) { ml += x[i]; mr += x[i + 32]; }
    ml /= 32.0; mr /= 32.0;
    double f5 = mr - ml; if (f5 < 0) f5 = -f5;
    int zc0 = 0, zc1 = 0;
    for (int i = 0; i < 31; i++) {
        if ((x[i] >= mu) != (x[i + 1] >= mu)) zc0++;
        if ((x[i + 32] >= mu) != (x[i + 33] >= mu)) zc1++;
    }
    int zc = zc0 - zc1; if (zc < 0) zc = -zc;
    double f6 = (double)zc;
    /* second-largest |residual| */
    double big1 = 0, big2 = 0;
    for (int i = 0; i < 64; i++) {
        if (ar[i] > big1) { big2 = big1; big1 = ar[i]; }
        else if (ar[i] > big2) big2 = ar[i];
    }
    /* half-window lag-1 autocorrelation gap */
    double sl = 0, sl2 = 0, cl = 0, sr = 0, sr2 = 0, cr = 0;
    for (int i = 0; i < 31; i++) {
        double a = x[i] - ml, b2 = x[i + 1] - ml;
        sl += a * b2; sl2 += a * a; cl += b2 * b2;
        a = x[i + 32] - mr; b2 = x[i + 33] - mr;
        sr += a * b2; sr2 += a * a; cr += b2 * b2;
    }
    double a0 = sl / (sl2 + cl + 1e-12), a1 = sr / (sr2 + cr + 1e-12);
    double f8 = a0 - a1; if (f8 < 0) f8 = -f8;
    f7a = big2; f7b = 0; (void)f7b;
    f[0] = f1; f[1] = f2; f[2] = f3; f[3] = f4; f[4] = f5; f[5] = f6; f[6] = f7a; f[7] = f8;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x52464C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int wF = hd[1];
    if (wF != F || nw != 16 + 4L * (3 * F + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 4), *sd = mu + F, *w = sd + F;
    float bias = w[F];
    unsigned char *xbuf = N ? slurp(argv[2], &nx) : NULL;
    double f[F];
    unsigned char out;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(xbuf, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, f);
        double s = (double)bias;
        for (int j = 0; j < F; j++) {
            double z = (f[j] - (double)mu[j]) / ((double)sd[j] < 1e-8 ? 1e-8 : (double)sd[j]);
            s += (double)w[j] * z;
        }
        out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```