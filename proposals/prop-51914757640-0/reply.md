```hypothesis
label-resid: standardized local-smoothness features (curvature, first/second differences, range, level) scored by a logistic unit whose decision threshold is tuned on the card's tuning split. Injected spikes, level shifts and frequency changes break local sinusoidal smoothness, so these features separate anomalies directly; inference needs only ~100 flops per item, far cheaper than byte lookup tables. It fails to qualify if dev accuracy is not above the majority floor, or trails label-linear by more than about one accuracy point.
```

```python
"""label-resid: local-smoothness residuals + logistic threshold for anomaly windows.
Deterministic (no RNG): full-batch gradient descent on standardized handcrafted features.
python3 -s -P train.py card.json train.in train.key weights.bin"""
import json
import struct
import sys

import numpy as np

MAGIC = 0x52455344
D = 64
NFEAT = 10
L2 = 1e-4
LRS = (0.05, 0.2, 1.0)
ITERS = (2000, 10000)
TUNE_FRAC = 0.2


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64)
    mu = x.mean(axis=1)
    sd = x.std(axis=1)
    rng = x.max(axis=1) - x.min(axis=1)
    c = x[:, 1:-1] - 0.5 * (x[:, :-2] + x[:, 2:])
    cmax = np.abs(c).max(axis=1)
    cmean = np.abs(c).mean(axis=1)
    d = np.diff(x, axis=1)
    dmax = np.abs(d).max(axis=1)
    dmean = np.abs(d).mean(axis=1)
    d2 = x[:, 2:] - x[:, :-2]
    d2max = np.abs(d2).max(axis=1)
    mdev = np.abs(x - mu[:, None]).max(axis=1)
    ratio = cmax / (sd + 1.0)
    return np.stack([mu, sd, rng, cmax, cmean, dmax, dmean, d2max, mdev, ratio], axis=1)


def fit_gd(Z, y, lr, iters):
    n, k = Z.shape
    w = np.zeros(k, np.float64)
    b = 0.0
    for _ in range(iters):
        z = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
        r = p - y
        gw = (Z.T @ r) / n + 2.0 * L2 * w
        gb = r.mean()
        w -= lr * gw
        b -= lr * gb
    return w, b


def main():
    card = json.load(open(sys.argv[1]))
    if int(card["input"]["bytes"]) != D:
        raise ValueError("unexpected input width")
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    n_tr = int(round((1.0 - TUNE_FRAC) * n))
    F = feats(X)
    mu = F[:n_tr].mean(axis=0)
    sd = F[:n_tr].std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Z = (F - mu) / sd
    yf = y.astype(np.float64)
    best = None
    for lr in LRS:
        for it in ITERS:
            w, b = fit_gd(Z[:n_tr], yf[:n_tr], lr, it)
            s = Z[n_tr:] @ w + b
            acc = float(((s >= 0.5) == y[n_tr:]).mean())
            if best is None or acc > best[0]:
                best = (acc, lr, it)
    _, lr, it = best
    w, b = fit_gd(Z, yf, lr, it)
    st = Z[n_tr:] @ w + b
    thr = 0.5
    best_acc = -1.0
    for t in np.unique(st):
        acc = float(((st >= t) == y[n_tr:]).mean())
        if acc > best_acc:
            best_acc = acc
            thr = float(t)
    out = struct.pack("<4i", MAGIC, D, NFEAT, 0)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    out += struct.pack("<f", thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: local-smoothness residuals scored by a logistic unit.
 * ./infer weights.bin in.rec N
 * Weights: int32 magic(0x52455344), d(64), nfeat(10), reserved; then float32
 * mu[nfeat], sd[nfeat], w[nfeat], b, thr. Predict 1 iff sigmoid(b + sum w_j*((f_j-mu_j)/sd_j)) >= thr. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MAGIC 0x52455344
#define D 64
#define NFEAT 10

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { perror("malloc"); exit(3); }
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = (uint32_t)buf[*pos] | ((uint32_t)buf[*pos + 1] << 8) |
                 ((uint32_t)buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + (long)k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {(unsigned char)(k & 255), (unsigned char)(k >> 8 & 255),
                          (unsigned char)(k >> 16 & 255), (unsigned char)(k >> 24)};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

static void features(const unsigned char *xi, double *f) {
    double xv[D];
    for (int j = 0; j < D; j++) xv[j] = (double)xi[j];
    double sum = 0.0;
    for (int j = 0; j < D; j++) sum += xv[j];
    double mean = sum / (double)D;
    double var = 0.0;
    for (int j = 0; j < D; j++) { double t = xv[j] - mean; var += t * t; }
    double sd = sqrt(var / (double)D);
    double xmin = xv[0], xmax = xv[0];
    for (int j = 1; j < D; j++) {
        if (xv[j] < xmin) xmin = xv[j];
        if (xv[j] > xmax) xmax = xv[j];
    }
    double cmax = 0.0, cmean = 0.0;
    for (int j = 1; j < D - 1; j++) {
        double c = xv[j] - 0.5 * (xv[j - 1] + xv[j + 1]);
        double a = fabs(c);
        if (a > cmax) cmax = a;
        cmean += a;
    }
    cmean /= (double)(D - 2);
    double dmax = 0.0, dmean = 0.0;
    for (int j = 1; j < D; j++) {
        double a = fabs(xv[j] - xv[j - 1]);
        if (a > dmax) dmax = a;
        dmean += a;
    }
    dmean /= (double)(D - 1);
    double d2max = 0.0;
    for (int j = 2; j < D; j++) {
        double a = fabs(xv[j] - xv[j - 2]);
        if (a > d2max) d2max = a;
    }
    double mdev = 0.0;
    for (int j = 0; j < D; j++) {
        double a = fabs(xv[j] - mean);
        if (a > mdev) mdev = a;
    }
    f[0] = mean; f[1] = sd; f[2] = xmax - xmin; f[3] = cmax; f[4] = cmean;
    f[5] = dmax; f[6] = dmean; f[7] = d2max; f[8] = mdev; f[9] = cmax / (sd + 1.0);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nfeat = hd[2];
    if (d != D || nfeat != NFEAT || nw != 16 + 4L * (3L * nfeat + 2L)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *fb = (const float *)(hd + 4);
    const float *mu = fb, *sd = mu + nfeat, *w = sd + nfeat;
    double b = (double)w[nfeat], thr = (double)w[nfeat + 1];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * nfeat);
    if (!f) { perror("malloc"); exit(3); }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, f);
        double z = b;
        for (int j = 0; j < nfeat; j++) {
            double fj = (f[j] - (double)mu[j]) / (double)sd[j];
            z += (double)w[j] * fj;
        }
       