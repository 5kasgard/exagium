```hypothesis
Family: label-anofeat — deterministic anomaly-feature logistic regression. Instead of learning weights over raw byte tables (label-linear), I compute 8 physics-motivated features per 64-sample window: max |first diff|, max |second diff| (spikes), max split-point half-mean difference (level shifts), zero-crossing rate and mean |diff| and diff std and mean |second diff| (frequency changes), and max deviation from the window median (outliers). A logistic model on these standardized features should separate the three injected anomaly types far better than a linear model on raw bytes, which cannot express spike/shift indicators cheaply. Training is full-batch Adam, fully deterministic with no RNG, so byte-identical weights are guaranteed. If dev accuracy does not beat label-linear (≈ the ~0.895 majority floor + a real margin), the hypothesis is wrong.
```

```python
"""label-anofeat: deterministic feature-based logistic model for fixed-size byte label tasks.
Features capture spikes, level shifts, and frequency changes; full-batch Adam, no RNG.
python3 -s -P train.py card.json train.in train.key weights.bin
weights.bin: int32 magic 0x314F4E41, int32 nf, float32 mean[nf], inv[nf], w[nf], bias."""
import json, struct, sys

import numpy as np

NF = 8
LR, STEPS, L2 = 0.05, 4000, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = X.astype(np.float64) / 255.0 - 0.5
    n = X.shape[1]
    d = np.diff(X, axis=1)                      # first differences
    dd = np.diff(d, axis=1)                     # second differences
    cs = np.cumsum(X, axis=1)
    t = np.arange(1, n, dtype=np.float64)
    m1 = cs[:, :-1] / t
    m2 = (cs[:, -1:] - cs[:, :-1]) / (n - t)
    med = np.median(X, axis=1, keepdims=True)
    f = [
        np.abs(d).max(axis=1),
        np.abs(dd).max(axis=1),
        np.abs(m1 - m2).max(axis=1),
        (d[:, 1:] * d[:, :-1] < 0).mean(axis=1),
        np.abs(d).mean(axis=1),
        np.abs(X - med).max(axis=1),
        d.std(axis=1),
        np.abs(dd).mean(axis=1),
    ]
    return np.stack(f, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n = Z.shape[0]
    w = np.zeros(NF)
    b = 0.0
    m = np.zeros(NF)
    v = np.zeros(NF)
    mb = vb = 0.0
    for t in range(1, STEPS + 1):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = p - y
        gw = Z.T @ g / n + L2 * w
        gb = g.mean()
        m = 0.9 * m + 0.1 * gw
        v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-12)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-12)
    inv = (1.0 / sd).astype("<f4")
    out = struct.pack("<2i", 0x314F4E41, NF)
    out += mu.astype("<f4").tobytes() + inv.tobytes() + w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N — feature logistic model, one byte class per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 8

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static double med64(const double *x) {
    double t[64];
    memcpy(t, x, sizeof t);
    for (int i = 1; i < 64; i++) { double k = t[i]; int j = i - 1;
        while (j >= 0 && t[j] > k) { t[j + 1] = t[j]; j--; } t[j + 1] = k; }
    return 0.5 * (t[31] + t[32]);
}

static void features(const unsigned char *xi, double *f) {
    double x[64], d[63], dd[62];
    for (int i = 0; i < 64; i++) x[i] = xi[i] / 255.0 - 0.5;
    for (int i = 0; i < 63; i++) d[i] = x[i + 1] - x[i];
    for (int i = 0; i < 62; i++) dd[i] = d[i + 1] - d[i];
    double cs = 0, tot = 0;
    for (int i = 0; i < 64; i++) tot += x[i];
    double bestsplit = 0;
    for (int t = 1; t < 64; t++) {
        cs += x[t - 1];
        double m1 = cs / t, m2 = (tot - cs) / (64 - t);
        double a = fabs(m1 - m2);
        if (a > bestsplit) bestsplit = a;
    }
    int zc = 0;
    double a1 = 0, a2 = 0, s1 = 0, s2 = 0, mxd = 0, mxdd = 0;
    for (int i = 0; i < 63; i++) {
        double ad = fabs(d[i]); a1 += ad; s1 += d[i] * d[i];
        if (ad > mxd) mxd = ad;
        if (i < 62) {
            double add = fabs(dd[i]); a2 += add; s2 += dd[i] * dd[i];
            if (add > mxdd) mxdd = add;
        }
    }
    for (int i = 0; i < 62; i++) if (d[i] * d[i + 1] < 0) zc++;
    double m = med64(x), mxdev = 0;
    for (int i = 0; i < 64; i++) { double a = fabs(x[i] - m); if (a > mxdev) mxdev = a; }
    double md = a1 / 63.0, sd = sqrt(s1 / 63.0 - md * md);
    f[0] = mxd; f[1] = mxdd; f[2] = bestsplit; f[3] = zc / 62.0;
    f[4] = md; f[5] = mxdev; f[6] = sd; f[7] = a2 / 62.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wp = slurp(argv[1], &nw);
    if (nw != 8 + 4 * NF * 3) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wp, 4); memcpy(&nf, wp + 4, 4);
    if (magic != 0x314F4E41 || nf != NF) { fprintf(stderr, "bad weights\n"); return 3; }
    const float *mean = (const float *)(wp + 8), *inv = mean + NF, *w = inv + NF;
    float bf; memcpy(&bf, w + NF, 4); double bias = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx || k != 64) { fprintf(stderr, "bad item %ld\n", i); return 3; }
        features(x + pos + 4, f);
        pos += 4 + k;
        double s = bias;
        for (int j = 0; j < NF; j++) s += w[j] * ((f[j] - mean[j]) * inv[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        putchar(out);
    }
    return 0;
}
```