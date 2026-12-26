```hypothesis
Family: label-specfeat — spectral + residual-shape features with a small logistic head, built for the anomaly card.
The anomalies are defined generatively: an injected spike, a +6sd level shift, or a frequency change. Raw-byte linear
models (label-linear) must discover these shapes from scratch; instead I compute, per 64-sample window, a 64-point
DFT magnitude spectrum (log-scaled, 33 bins: catches frequency change), dispersion stats, first/second difference
extremes (catches spikes), max deviation from a 5-sample moving average and from a least-squares line (catches level
shift and spikes), and lag-1 autocorrelation. A z-scored L2-regularized logistic head over these ~41 features is a
much better-matched inductive bias than a per-byte lookup table, and inference costs only one 64-point DFT plus a
41-dot-product per item, far below a 64x256x2 table walk.
Falsification: if dev accuracy of this family does not exceed label-linear's (and its ns/item is not lower when equal),
the spectral/residual features are not capturing the injected anomaly types and the family should be dropped.
```
```python
"""label-specfeat: spectral + residual-shape features + logistic head for 64-sample byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per window: 33 log-DFT magnitudes (real 64-pt DFT), mean, std, mean|d1|, max|d1|, max|d2|,
max|x-MA5|, max|x-linfit|, lag-1 autocorr.  z-scored, Adam-trained softmax with sqrt-balanced class weights.
Weights: int32 magic 0x41524631, F, C; float32 mu[F], sd[F], W[C][F], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, EPOCHS, BATCH = 1, 0.02, 1e-4, 400, 128
MAGIC = 0x41524631


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n, d) float64 byte values 0..255, d assumed 64 (N = d used below)
    n, d = X.shape
    N = d
    kk = np.arange(N // 2 + 1)
    ang = -2.0 * math.pi * np.outer(kk, np.arange(N)) / N
    cos, sin = np.cos(ang), np.sin(ang)
    re = X @ cos.T
    im = X @ sin.T
    mag = np.sqrt(re * re + im * im) / N
    F = [np.log1p(mag)]
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True) + 1e-12
    F += [mu[:, 0], sd[:, 0]]
    d1 = np.diff(X, axis=1)
    d2 = np.diff(X, 2, axis=1)
    F += [np.abs(d1).mean(axis=1), np.abs(d1).max(axis=1), np.abs(d2).max(axis=1)]
    # max |x - centered 5-tap moving average| (edges: shrink window)
    cs = np.cumsum(np.pad(X, ((0, 0), (1, 0))), axis=1)
    ma = np.empty_like(X)
    for i in range(N):
        lo, hi = max(0, i - 2), min(N - 1, i + 2)
        ma[:, i] = (cs[:, hi + 1] - cs[:, lo]) / (hi - lo + 1)
    F += [np.abs(X - ma).max(axis=1)]
    # max |x - least-squares line|
    t = np.arange(N, dtype=np.float64)
    tc = t - t.mean()
    slope = (X * tc).sum(axis=1) / (tc * tc).sum()
    line = mu[:, 0][:, None] + slope[:, None] * tc[None, :]
    F += [np.abs(X - line).max(axis=1)]
    # lag-1 autocorrelation
    xc = X - mu
    F += [(xc[:, :-1] * xc[:, 1:]).sum(axis=1) / ((xc * xc).sum(axis=1) + 1e-12)]
    return np.stack(F, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Zraw = features(X)
    Fd = Zraw.shape[1]
    mu, sd = Zraw.mean(axis=0), Zraw.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = ((Zraw - mu) / sd).astype(np.float32)
    n = len(y)
    # sqrt-balanced class weights
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    w = np.sqrt(n / (C * np.maximum(cnt, 1)))
    sw = w[y].astype(np.float32)
    rng = np.random.default_rng(SEED)
    Wt = np.zeros((Fd, C), np.float32)
    b = np.zeros(C, np.float32)
    mW = np.zeros_like(Wt); vW = np.zeros_like(Wt)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, ww = Z[idx], y[idx], sw[idx]
            S = z @ Wt + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P *= ww[:, None]
            P /= ww.sum()
            gW = (z.T @ P).astype(np.float32) + L2 * Wt
            gb = P.sum(axis=0).astype(np.float32)
            t += 1
            for p, g, m, v in ((Wt, gW, mW, vW), (b, gb, mb, vb)):
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, Fd, C, card["input"]["bytes"])
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += Wt.T.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-specfeat: ./infer weights.bin in.rec N
 * Features per 64-byte window: 33 log-DFT magnitudes + 8 shape stats, z-scored with stored mu/sd, argmax over C.
 * Weights: int32 magic 0x41524631, F, C, d; float32 mu[F], sd[F], W[C][F], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 64
#define MAXF 64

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

static void compute_features(const unsigned char *xb, int d, double *f) {
    double x[MAXD];
    for (int i = 0; i < d; i++) x[i] = (double)xb[i];
    int H = d / 2 + 1;
    for (int k = 0; k < H; k++) {
        double re = 0, im = 0;
        for (int i = 0; i < d; i++) {
            double a = -2.0 * M_PI * k * i / d;
            re += x[i] * cos(a); im += x[i] * sin(a);
        }
        double m = sqrt(re * re + im * im) / d;
        f[k] = log1p(m);
    }
    int o = H;
    double mean = 0; for (int i = 0; i < d; i++) mean += x[i]; mean /= d;
    double var = 0; for (int i = 0; i < d; i++) var += (x[i] - mean) * (x[i] - mean);
    double sd = sqrt(var / d) + 1e-12;
    f[o++] = mean; f[o++] = sd;
    double m1 = 0, mx1 = 0, mx2 = 0;
    for (int i = 0; i + 1 < d; i++) { double a = fabs(x[i + 1] - x[i]); m1 += a; if (a > mx1) mx1 = a; }
    m1 /= (d - 1);
    for (int i = 0; i + 2 < d; i++) { double a = fabs(x[i + 2] - 2 * x[i + 1] + x[i]); if (a > mx2) mx2 = a; }
    f[o++] = m1; f[o++] = mx1; f[o++] = mx2;
    double cs[MAXD + 1]; cs[0] = 0;
    for (int i = 0; i < d; i++) cs[i + 1] = cs[i] + x[i];
    double mxma = 0;
    for (int i = 0; i < d; i++) {
        int lo = i - 2 < 0 ? 0 : i - 2, hi = i + 2 > d - 1 ? d - 1 : i + 2;
        double ma = (cs[hi + 1] - cs[lo]) / (hi - lo + 1);
        double a = fabs(x[i] - ma); if (a > mxma) mxma = a;
    }
    f[o++] = mxma;
    double tc = (d - 1) / 2.0, stt = 0, sty = 0;
    for (int i = 0; i < d; i++) { double t = i - tc; stt += t * t; sty += t * (x[i] - mean); }
    double slope = sty / stt;
    double mxl = 0;
    for (int i = 0; i < d; i++) {
        double line = mean + slope * (i - tc);
        double a = fabs(x[i] - line); if (a > mxl) mxl = a;
    }
    f[o++] = mxl;
    double num = 0, den = 0;
    for (int i = 0; i < d; i++) { double c = x[i] - mean; den += c * c; if (i + 1 < d) num += c * (x[i + 1] - mean); }
    f[o++] = num / (den + 1e-12);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x41524631) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2], d = hd[3];
    if (F < 1 || F > MAXF || C < 1 || C > 256 || d < 1 || d > MAXD ||
        nw != 16 + 4L * (2L * F + (long)C * F + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[MAXF];
    double S[256];
    unsigned char best, out1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        compute_features(xi, d, f);
        int bc = 0;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++) s += ((f[j] - mu[j]) / sd[j]) * W[(long)c * F + j];
            S[c] = s;
            if (s > S[bc]) bc = c;
        }
        best = (unsigned char)bc;
        (void)out1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```