```hypothesis
Family: label-anofeat — robust statistical anomaly features + logistic head (weights.bin = feature standardization + linear layer).
The anomalies are defined by generative mechanisms (point spike in a smooth sinusoid, level shift, frequency change), which are
exactly what scale-invariant statistics capture: max/MAD-based robust z-scores (spike), max split-point mean shift (level shift),
and DFT magnitude ratios at low k (frequency change). A per-byte-position linear table (label-linear) cannot represent these
position-invariant tests well, because sinusoid phase varies per window, so class signal is not tied to byte values at fixed
positions. Features are standardized with train-split stats; the logistic head trains deterministically (seed 1, Adam).
We should beat label-linear on dev accuracy. If dev accuracy is <= label-linear's, the features are redundant with what the
table already learns and the family does not work here.
```

```python
"""label-anofeat: robust anomaly features + logistic head for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features per 64-byte window (all scale-invariant, computed on raw byte values):
  0 max robust z (median/MAD), 1 mean of top-3 robust z, 2 max split-point mean shift / sd,
  3 max |first difference| / mean|diff|, 4 mean|diff| / sd, 5..8 |DFT_k| / L2 energy for k=1..4.
Standardized by train mean/sd; softmax logistic regression, Adam lr 5e-2, L2 1e-4, minibatch 64, 300 epochs.
weights.bin: int32 magic 0x31464E41, d, F, C; float32 mu[F], sd[F], b[C], W[F][C]."""
import json, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 5e-2, 1e-4, 64, 300


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    Xf = X.astype(np.float64)
    srt = np.sort(Xf, axis=1)
    med = (srt[:, 31] + srt[:, 32]) / 2.0
    dev = np.abs(Xf - med[:, None])
    dsrt = np.sort(dev, axis=1)
    mad = (dsrt[:, 31] + dsrt[:, 32]) / 2.0
    rsd = 1.4826 * mad + 1e-6
    zs = np.sort(dev / rsd[:, None], axis=1)[:, ::-1]
    f0 = zs[:, 0]
    f1 = zs[:, :3].mean(axis=1)
    mean = Xf.mean(axis=1)
    sd = Xf.std(axis=1) + 1e-9
    c = np.cumsum(Xf, axis=1)
    left = c[:, :63] / np.arange(1, 64)
    right = (c[:, 63][:, None] - c[:, :63]) / np.arange(63, 0, -1)
    f2 = np.abs(right - left).max(axis=1) / sd
    ad = np.abs(np.diff(Xf, axis=1))
    f3 = ad.max(axis=1) / (ad.mean(axis=1) + 1e-9)
    f4 = ad.mean(axis=1) / sd
    Xc = Xf - mean[:, None]
    denom = np.sqrt((Xc ** 2).sum(axis=1)) + 1e-9
    j = np.arange(64)
    out = [f0, f1, f2, f3, f4]
    for k in range(1, 5):
        ang = 2.0 * np.pi * j * k / 64.0
        re = (Xc * np.cos(ang)).sum(axis=1)
        im = -(Xc * np.sin(ang)).sum(axis=1)
        out.append(np.hypot(re, im) / denom)
    return np.stack(out, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Ft = feats(X)
    F = Ft.shape[1]
    mu = Ft.mean(axis=0)
    sdv = Ft.std(axis=0)
    sdv = np.where(sdv < 1e-6, 1.0, sdv)
    Z = ((Ft - mu) / sdv).astype(np.float32)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gW = z.T @ g + L2 * W
            gb = g.sum(axis=0)
            t += 1
            for p, gr, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = (struct.pack("<4i", 0x31464E41, d, F, C)
           + mu.astype("<f4").tobytes() + sdv.astype("<f4").tobytes()
           + b.astype("<f4").tobytes() + W.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat infer: ./infer weights.bin in.rec N
 * Recomputes the robust anomaly features per window (see train.py), standardizes them, and
 * emits the argmax class byte. Weights: int32 magic 0x31464E41, d, F, C; float32 mu[F], sd[F], b[C], W[F][C]. */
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

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void features(const unsigned char *xi, int d, double *f) {
    double x[512], cs[513], srt[512], dev[512], ds[512], zs[512];
    if (d > 512) { fprintf(stderr, "window too large\n"); exit(3); }
    double sum = 0.0;
    cs[0] = 0.0;
    for (int j = 0; j < d; j++) { x[j] = xi[j]; sum += x[j]; cs[j + 1] = cs[j] + x[j]; }
    double mean = sum / d, var = 0.0;
    for (int j = 0; j < d; j++) var += (x[j] - mean) * (x[j] - mean);
    double sd = sqrt(var / d) + 1e-9;
    memcpy(srt, x, sizeof(double) * d);
    qsort(srt, d, sizeof(double), cmp_d);
    double med = (srt[d / 2 - 1] + srt[d / 2]) / 2.0;
    for (int j = 0; j < d; j++) dev[j] = fabs(x[j] - med);
    memcpy(ds, dev, sizeof(double) * d);
    qsort(ds, d, sizeof(double), cmp_d);
    double mad = (ds[d / 2 - 1] + ds[d / 2]) / 2.0;
    double rsd = 1.4826 * mad + 1e-6;
    for (int j = 0; j < d; j++) zs[j] = dev[j] / rsd;
    qsort(zs, d, sizeof(double), cmp_d);
    f[0] = zs[d - 1];
    f[1] = (zs[d - 1] + zs[d - 2] + zs[d - 3]) / 3.0;
    double best = 0.0;
    for (int s = 1; s < d; s++) {
        double left = cs[s] / s, right = (cs[d] - cs[s]) / (double)(d - s);
        double v = fabs(right - left) / sd;
        if (v > best) best = v;
    }
    f[2] = best;
    double adsum = 0.0, admax = 0.0;
    for (int j = 0; j + 1 < d; j++) {
        double a = fabs(x[j + 1] - x[j]);
        adsum += a;
        if (a > admax) admax = a;
    }
    double adm = adsum / (d - 1);
    f[3] = admax / (adm + 1e-9);
    f[4] = adm / sd;
    double denom = 0.0;
    for (int j = 0; j < d; j++) denom += (x[j] - mean) * (x[j] - mean);
    denom = sqrt(denom) + 1e-9;
    for (int k = 1; k <= 4; k++) {
        double re = 0.0, im = 0.0;
        for (int j = 0; j < d; j++) {
            double ang = 2.0 * M_PI * (double)j * (double)k / (double)d;
            re += (x[j] - mean) * cos(ang);
            im -= (x[j] - mean) * sin(ang);
        }
        f[4 + k] = sqrt(re * re + im * im) / denom;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31464E41) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d < 1 || d > 512 || F < 9 || F > 1024 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * F + C + (long)F * C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sdv = mu + F;
    const float *b = sdv + F, *W = b + C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[1024];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, f);
        int best = 0;
        double bs = -1e300;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++) {
                double z = (f[j] - mu[j]) / (sdv[j] > 0 ? sdv[j] : 1.0f);
                s += W[(long)j * C + c] * z;
            }
            if (s > bs) { bs = s; best = c; }
        }
        unsigned char ob = (unsigned char)best;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&ob, 1, 1, stdout);
    }
    return 0;
}
```