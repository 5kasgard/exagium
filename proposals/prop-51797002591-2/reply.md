```hypothesis
Family: label-spec — spectral/shape features + logistic regression, a new family (not linear-on-bytes, GBDT, kNN, or n-gram).
Why: the three anomaly types have compact signatures in handcrafted features — spikes show up as a large deviation from the
4-neighbour mean and in the max second difference; level shifts in the first-16 vs last-16 mean difference; frequency changes
in the DFT magnitude profile (k = 1..16). A 22-feature logistic model should isolate these far better than label-linear's
per-byte lookup tables, which cannot represent temporal relationships between samples at all, while remaining deterministic,
cheap to train (seconds) and fast at inference (a few hundred flops per item, no tables).
Failure mode: if injected anomalies are too subtle after byte quantization for these features, or frequency change shows
mostly as broadband noise indistinguishable from the sinusoid base, dev accuracy will land at or below label-linear's
(approximately majority + small gain); that result would show the feature set does not capture the anomaly modes.
```

```python
"""label-spec: spectral/shape features + logistic regression for 64-sample ordinal windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed fixed, single thread)
Features (from decoded samples x = b*8/255 - 4): mean, std, mean(first 16) - mean(last 16),
max |x - 4-neighbour mean| (spike), max |second difference|, lag-1 autocorrelation, |DFT_k|/64 for k=1..16.
Weights: int32 magic 0x54414553, F, C; float32 mu[F], sd[F], W[F*C], b[C]. Inference: argmax (first wins)."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x54414553
EPOCHS, LR, L2, CW = 4000, 0.5, 1e-3, 2.0  # CW: positive-class weight (mild, for the 10% imbalance)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    n, d = X.shape
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    m = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1)
    xc = x - m
    cols = [x.mean(axis=1), sd, x[:, :16].mean(axis=1) - x[:, -16:].mean(axis=1)]
    xp = np.pad(x, ((0, 0), (2, 2)), mode="edge")
    nb = (np.roll(xp, -1, 1) + np.roll(xp, 1, 1) + np.roll(xp, -2, 1) + np.roll(xp, 2, 1)) / 4.0
    cols.append(np.abs(xp - nb).max(axis=1))
    cols.append(np.abs(x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]).max(axis=1))
    var = sd * sd
    den = np.where(var > 1e-12, var * (d - 1), 1.0)
    ac1 = (xc[:, :-1] * xc[:, 1:]).sum(axis=1) / den
    cols.append(ac1)
    t = np.arange(d)
    for k in range(1, 17):
        ang = 2.0 * math.pi * k * t / d
        re = (xc * np.cos(ang)).sum(axis=1)
        im = (xc * np.sin(ang)).sum(axis=1)
        cols.append(np.sqrt(re * re + im * im) / d)
    return np.stack(cols, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X[:1]).shape[1]
    Zr = features(X)
    mu = Zr.mean(axis=0)
    sd = Zr.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = (Zr - mu) / sd
    n = Z.shape[0]
    w = np.zeros(F, dtype=np.float64)
    b = 0.0
    wts = np.where(y == 1.0, CW, 1.0)
    for _ in range(EPOCHS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        r = (p - y) * wts / n
        gw = Z.T @ r + L2 * w
        gb = r.sum()
        w -= LR * gw
        b -= LR * gb
    W = np.zeros((F, C), dtype=np.float64)
    W[:, 1] = w  # class 0 fixed at 0 (logistic parameterization)
    bb = np.zeros(C, dtype=np.float64)
    bb[1] = b
    out = struct.pack("<3i", MAGIC, F, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += bb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-spec: ./infer weights.bin in.rec N — spectral/shape features + linear classifier.
 * Weights: int32 magic 0x54414553, F, C; float32 mu[F], sd[F], W[F*C], b[C]. Output: one byte per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NK 16
#define NF (6 + NK)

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

static double cs[NK][D], sn[NK][D];

static void feat(const unsigned char *rec, double *f) {
    double x[D], m = 0.0, v = 0.0;
    for (int t = 0; t < D; t++) { x[t] = rec[t] * (8.0 / 255.0) - 4.0; m += x[t]; }
    m /= D;
    for (int t = 0; t < D; t++) { double e = x[t] - m; v += e * e; }
    v /= D;
    double sd = sqrt(v);
    double m1 = 0.0, m2 = 0.0;
    for (int t = 0; t < 16; t++) { m1 += x[t]; m2 += x[D - 16 + t]; }
    double spike = 0.0, sdif = 0.0;
    for (int t = 0; t < D; t++) {
        double a = x[t > 1 ? t - 2 : 0], b = x[t > 0 ? t - 1 : 0];
        double c = x[t < D - 1 ? t + 1 : D - 1], e = x[t < D - 2 ? t + 2 : D - 1];
        double d1 = fabs(x[t] - (a + b + c + e) / 4.0);
        if (d1 > spike) spike = d1;
        if (t >= 2) {
            double d2 = fabs(x[t] - 2.0 * x[t - 1] + x[t - 2]);
            if (d2 > sdif) sdif = d2;
        }
    }
    double ac1 = 0.0, den = v * (D - 1);
    if (den < 1e-12) den = 1.0;
    for (int t = 0; t < D - 1; t++) ac1 += (x[t] - m) * (x[t + 1] - m);
    ac1 /= den;
    int j = 0;
    f[j++] = m; f[j++] = sd; f[j++] = m1 / 16.0 - m2 / 16.0;
    f[j++] = spike; f[j++] = sdif; f[j++] = ac1;
    for (int k = 0; k < NK; k++) {
        double re = 0.0, im = 0.0;
        for (int t = 0; t < D; t++) { double e = x[t] - m; re += e * cs[k][t]; im += e * sn[k][t]; }
        f[j++] = sqrt(re * re + im * im) / D;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    for (int k = 1; k <= NK; k++)
        for (int t = 0; t < D; t++) {
            double a = 2.0 * M_PI * k * t / D;
            cs[k - 1][t] = cos(a); sn[k - 1][t] = sin(a);
        }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F, C;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (magic != 0x54414553 || F != NF || C < 1 || C > 256 ||
        nw != 12L + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *sd = mu + F, *W = sd + F, *bb = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF], z[NF], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        feat(xi, f);
        for (int j = 0; j < F; j++) {
            double d = sd[j] < 1e-9f ? 1.0 : sd[j];
            z[j] = (f[j] - mu[j]) / d;
        }
        for (int c = 0; c < C; c++) {
            s[c] = bb[c];
            for (int j = 0; j < F; j++) s[c] += W[(long)j * C + c] * z[j];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```