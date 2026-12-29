```hypothesis
label-spec: fixed anomaly features per 64-sample window (mean, std, range, first-difference energy, half-window mean shift, 16 normalized rfft magnitudes, peak fraction) plus a class-weighted logistic regression; the decision threshold is chosen on the tuning split (last 20% of train.in) to maximize accuracy. Spikes, level shifts and frequency changes each strongly disturb these features, so dev accuracy should clearly beat label-linear at a tiny cost per item (one 64-point DFT). The family fails if dev accuracy is not above ~0.98 or not better than label-linear.
```

```python
"""label-spec: anomaly detection from fixed spectral/time-domain features + logistic regression.

Deterministic, stdlib + numpy only, single thread. Features per 64-byte window:
mean, std, range, first-difference energy, absolute half-window mean shift,
normalized rfft magnitudes of bins 1..16, and peak magnitude fraction.
A class-weighted logistic regression is trained with Adam on all of train.in;
the decision threshold is chosen on the tuning split (last 20% of train.in,
file order) to maximize accuracy. Exported: magic 0x53504543 ("SPEC"), nf,
float32 mu[nf], sd[nf], w[nf], bias, threshold."""
import json
import math
import struct
import sys

import numpy as np

MAGIC = 0x53504543
NF = 22
L2 = 1e-4
LR = 0.05
ITERS = 4000
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = v.shape[0]
    mean = v.mean(axis=1)
    std = v.std(axis=1)
    rng = v.max(axis=1) - v.min(axis=1)
    d = np.diff(v, axis=1)
    rough = np.sum(d * d, axis=1)
    half = np.abs(v[:, :32].mean(axis=1) - v[:, 32:].mean(axis=1))
    F = np.fft.rfft(v, axis=1)
    mag = np.abs(F[:, 1:17])
    energy = np.sum(v * v, axis=1) + 1e-9
    spec = mag / energy[:, None]
    peak = mag.max(axis=1) / energy
    return np.concatenate(
        [mean[:, None], std[:, None], rng[:, None], rough[:, None], half[:, None], spec, peak[:, None]],
        axis=1,
    )


def sigmoid(a):
    return 1.0 / (1.0 + np.exp(-np.clip(a, -60.0, 60.0)))


def fit_adam(Z, y, wgt, iters):
    n, k = Z.shape
    W = np.zeros(k, np.float64)
    b = 0.0
    mW = np.zeros(k, np.float64)
    vW = np.zeros(k, np.float64)
    mB = 0.0
    vB = 0.0
    for t in range(1, iters + 1):
        a = Z @ W + b
        p = sigmoid(a)
        r = wgt * (p - y)
        gW = (Z * r[:, None]).mean(axis=0) + L2 * W
        gB = r.mean()
        mW = BETA1 * mW + (1.0 - BETA1) * gW
        vW = BETA2 * vW + (1.0 - BETA2) * gW * gW
        mB = BETA1 * mB + (1.0 - BETA1) * gB
        vB = BETA2 * vB + (1.0 - BETA2) * gB * gB
        W -= LR * (mW / (1.0 - BETA1 ** t)) / (np.sqrt(vW / (1.0 - BETA2 ** t)) + EPS)
        b -= LR * (mB / (1.0 - BETA1 ** t)) / (np.sqrt(vB / (1.0 - BETA2 ** t)) + EPS)
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    d = int(card["input"]["bytes"])
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]
    F = features(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    n_pos = max(int(y.sum()), 1)
    n_neg = n - n_pos
    wgt = np.where(y > 0.5, n / (2.0 * n_pos), n / (2.0 * n_neg))
    W, b = fit_adam(Z, y, wgt, ITERS)
    cut = int(math.ceil(0.2 * n))
    Zt, yt = Z[n - cut:], y[n - cut:]
    s = Zt @ W + b
    order = np.argsort(s, kind="mergesort")
    best_thr = float(s.max()) + 1.0
    best_acc = float(np.mean(yt == 0.0))
    prev = None
    for idx in order:
        thr = float(s[idx])
        if prev is not None and thr == prev:
            continue
        prev = thr
        pred = (s >= thr).astype(np.float64)
        acc = float(np.mean(pred == yt))
        if acc > best_acc:
            best_acc = acc
            best_thr = thr
    out = struct.pack("<2i", MAGIC, NF)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += struct.pack("<2f", float(b), float(best_thr))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-spec: spectral/time-domain anomaly features + logistic regression.
   ./infer weights.bin in.rec N
   Weights format: int32 magic 0x53504543, int32 nf; float32 mu[nf], sd[nf],
   w[nf], bias, threshold.  Predict class 1 iff w·((f-mu)/sd) + bias >= threshold. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MAGIC 0x53504543u
#define DIM 64
#define NF 22

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "alloc fail\n"); exit(3); }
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

static void compute_features(const unsigned char *xi, double *f) {
    double v[DIM];
    double sum = 0.0, sum2 = 0.0;
    for (int j = 0; j < DIM; j++) {
        double t = (double)xi[j] * (8.0 / 255.0) - 4.0;
        v[j] = t;
        sum += t;
        sum2 += t * t;
    }
    double mean = sum / (double)DIM;
    double var = sum2 / (double)DIM - mean * mean;
    if (var < 0.0) var = 0.0;
    double std = sqrt(var);
    double mn = v[0], mx = v[0];
    for (int j = 1; j < DIM; j++) {
        if (v[j] < mn) mn = v[j];
        if (v[j] > mx) mx = v[j];
    }
    double range = mx - mn;
    double rough = 0.0;
    for