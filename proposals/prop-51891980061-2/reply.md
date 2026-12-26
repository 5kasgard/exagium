```hypothesis
Family: label-sigfeat — phase-invariant spectral + residual statistics with a logistic head.
The three anomaly types (spike, level shift, frequency change) are hard for label-linear because the
carrier sinusoid has arbitrary phase, so a per-byte table must waste capacity re-learning the waveform.
Instead we extract 20 phase-invariant features per window: log DFT magnitudes and spectral shares at
k=1..6 (frequency change moves energy across bins), and time-domain stats on the physical signal:
max |diff|, mean |diff|, max 2nd diff, max residual after a 3-tap median filter (spikes), std, mean,
range and max |x| (level shift). A standardized logistic head on these features should separate the
classes with far fewer effective parameters and lower inference cost (O(d) adds, no 256-entry tables).
Failure mode: if anomalies are already linearly separable in raw byte space, label-linear will match or
beat this on dev accuracy; then the family is not useful.
Deterministic (seed 1), numpy only, well within limits; weights file validated for exact size in infer.c.
```

```python
"""label-sigfeat: phase-invariant spectral + residual features, logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features per 64-byte window (physical units x = b*8/255 - 4):
  0..5   log1p(10 * |DFT_k| / 32) for k = 1..6
  6..11  share of spectral energy at k = 1..6
  12..19 mean, std, mean|d1|, max|d1|, max|d2|, max|x - med3|, range, max|x|
Weights: int32 magic 0x53464531, m, C, 0; float32 mu[m], inv[m], W[m][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 0.05, 1e-4, 64, 300
MAGIC, D = 0x53464531, 64


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    t = np.arange(D, dtype=np.float64)
    F, mags = [], []
    for k in range(1, 7):
        c, s = np.cos(2 * np.pi * k * t / D), np.sin(2 * np.pi * k * t / D)
        mag = np.hypot(x @ c, x @ s) / (D / 2.0)
        mags.append(mag)
        F.append(np.log1p(mag * 10.0))
    mags = np.stack(mags, axis=1)
    shares = mags / (mags.sum(axis=1, keepdims=True) + 1e-9)
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    med3 = np.median(np.stack([x[:, :-2], x[:, 1:-1], x[:, 2:]], axis=1), axis=1)
    resid = np.abs(x[:, 1:-1] - med3).max(axis=1)
    F.extend([shares[:, k] for k in range(6)])
    F.extend([x.mean(1), x.std(1), np.abs(d1).mean(1), np.abs(d1).max(1),
              np.abs(d2).max(1), resid, x.max(1) - x.min(1), np.abs(x).max(1)])
    return np.stack(F, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    n, m = F.shape
    mu, sd = F.mean(0), F.std(0)
    inv = np.where(sd > 1e-12, 1.0 / np.where(sd > 1e-12, sd, 1.0), 0.0)
    Z = ((F - mu) * inv).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W = np.zeros((m, C), np.float32)
    b = np.zeros(C, np.float32)
    state = [(np.zeros_like(W), np.zeros_like(W)), (np.zeros_like(b), np.zeros_like(b))]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s0 in range(0, n, BATCH):
            idx = order[s0:s0 + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gW = z.T @ g + L2 * W
            gb = g.sum(0)
            t += 1
            for i, (p, gr) in enumerate(zip((W, b), (gW, gb))):
                mm, vv = state[i]
                mm *= 0.9; mm += 0.1 * gr
                vv *= 0.999; vv += 0.001 * gr * gr
                p -= LR * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, m, C, 0)
    out += mu.astype("<f4").tobytes() + inv.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfeat: ./infer weights.bin in.rec N
 * Recomputes the 20 spectral/residual features per 64-byte record and applies a linear head.
 * Weights: int32 magic 0x53464531, m, C, 0; float32 mu[m], inv[m], W[m][C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NFEAT 20
#define MAGIC 0x53464531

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

static double med3(double a, double b, double c) {
    if (a > b) { double t = a; a = b; b = t; }
    if (b > c) b = c;
    return a > b ? a : b;
}

static void features(const unsigned char *xb_, const float *mu, const float *inv, double *z) {
    double x[D], mag[6], sum = 0.0;
    for (int j = 0; j < D; j++) x[j] = (double)xb_[j] * (8.0 / 255.0) - 4.0;
    for (int k = 0; k < 6; k++) {
        double re = 0.0, im = 0.0;
        for (int j = 0; j < D; j++) {
            double ang = 2.0 * M_PI * (k + 1) * j / D;
            re += x[j] * cos(ang); im += x[j] * sin(ang);
        }
        mag[k] = sqrt(re * re + im * im) / (D / 2.0);
        sum += mag[k];
    }
    double f[NFEAT];
    for (int k = 0; k < 6; k++) {
        f[k] = log1p(mag[k] * 10.0);
        f[6 + k] = mag[k] / (sum + 1e-9);
    }
    double mean = 0.0, meanabs = 0.0, maxd1 = 0.0, maxd2 = 0.0, maxres = 0.0;
    double mn = x[0], mx = x[0], maxabs = 0.0;
    for (int j = 0; j < D; j++) {
        mean += x[j];
        if (x[j] < mn) mn = x[j];
        if (x[j] > mx) mx = x[j];
        if (fabs(x[j]) > maxabs) maxabs = fabs(x[j]);
    }
    mean /= D;
    double var = 0.0;
    for (int j = 0; j < D - 1; j++) {
        double d1 = x[j + 1] - x[j];
        meanabs += fabs(d1) / (D - 1);
        if (fabs(d1) > maxd1) maxd1 = fabs(d1);
        if (j < D - 2) {
            double d2 = x[j + 2] - 2.0 * x[j + 1] + x[j];
            if (fabs(d2) > maxd2) maxd2 = fabs(d2);
        }
    }
    for (int j = 1; j < D - 1; j++) {
        double r = fabs(x[j] - med3(x[j - 1], x[j], x[j + 1]));
        if (r > maxres) maxres = r;
    }
    for (int j = 0; j < D; j++) { double e = x[j] - mean; var += e * e; }
    var /= D;
    f[12] = mean; f[13] = sqrt(var); f[14] = meanabs; f[15] = maxd1;
    f[16] = maxd2; f[17] = maxres; f[18] = mx - mn; f[19] = maxabs;
    for (int i = 0; i < NFEAT; i++) z[i] = ((double)f[i] - mu[i]) * inv[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != (int32_t)MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int m = hd[1], C = hd[2];
    if (m != NFEAT || C < 1 || C > 256 || hd[3] != 0 ||
        nw != 16 + 4L * (2L * m + (long)m * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *inv = mu + m;
    const float *W = inv + m, *b = W + (long)m * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double z[NFEAT];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, mu, inv, z);
        int best = 0;
        double bests = b[0];
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < m; j++) s += z[j] * W[(long)j * C + c];
            if (c == 0 || s > bests) { bests = s; best = c; }
        }
        unsigned char out = (unsigned char)best;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```