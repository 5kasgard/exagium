```hypothesis
Family: label-anoprobe — deterministic anomaly-statistic features + logistic head. Instead of learning a
linear map over raw byte tables, we compute hand-built time-series statistics per 64-sample window
(max |first/second difference|, mean |diff|, half-window mean gap (level shift), robust median deviation
(MAD, max dev), half-window zero-crossing count difference and smoothed-residual RMS/max (frequency
change)), z-score them on train, and fit plain L2 logistic regression. The three injected anomaly types
are each directly exposed by one or two of these features, so a 10-parameter linear probe on them should
generalize better than a 64*2-table linear model on quantized bytes, at ~50x fewer inference ops.
Failure mode: if dev accuracy <= label-linear's or <= majority floor (0.9), the features miss the
anomaly types (e.g. subtle frequency changes) and the family should be dropped.
```
```python
"""label-anoprobe: hand-built anomaly statistics + logistic head for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features (computed identically in infer.c, double precision):
 0 max|first diff|  1 max|second diff|  2 mean|first diff|  3 |mean(x[32:])-mean(x[:32])|
 4 mean|x-med|      5 max|x-med|        6 |zerocross(half2)-zerocross(half1)| around global mean
 7 RMS of residual after 3-point smoothing   8 max|that residual|   9 mean|second diff|
Weights: int32 magic 0x414E4F31, K, C; float32 mu[K], sd[K], W[K][C], b[C]."""
import json, struct, sys

import numpy as np

SEED, ITERS, LR, L2 = 1, 4000, 0.5, 1e-3
MAGIC = 0x414E4F31
K = 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64)
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    med = np.median(x, axis=1, keepdims=True)
    m = x.mean(axis=1, keepdims=True)
    s = x - m
    pos = s > 0
    zc = (pos[:, 1:] != pos[:, :-1])
    zc1 = zc[:, :31].sum(axis=1)          # crossings inside first half
    zc2 = zc[:, 32:].sum(axis=1)          # crossings inside second half
    sm = (x[:, :-2] + x[:, 1:-1] + x[:, 2:]) / 3.0
    res = x[:, 1:-1] - sm
    return np.column_stack([
        np.abs(d1).max(axis=1),
        np.abs(d2).max(axis=1),
        np.abs(d1).mean(axis=1),
        np.abs(x[:, 32:].mean(axis=1) - x[:, :32].mean(axis=1)),
        np.abs(x - med).mean(axis=1),
        np.abs(x - med).max(axis=1),
        np.abs(zc2 - zc1).astype(np.float64),
        np.sqrt((res * res).mean(axis=1)),
        np.abs(res).max(axis=1),
        np.abs(d2).mean(axis=1),
    ])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(X)
    n = F.shape[0]
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = (F - mu) / sd
    # logistic regression, full-batch GD with fixed iterations (deterministic)
    W = np.zeros((K, C))
    b = np.zeros(C)
    Y = np.eye(C)[y]
    for _ in range(ITERS):
        s = Z @ W + b
        s -= s.max(axis=1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        W -= LR * (Z.T @ G + L2 * W)
        b -= LR * G.sum(axis=0)
    out = struct.pack("<3i", MAGIC, K, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anoprobe: ./infer weights.bin in.rec N
 * Features per 64-byte record (identical math to train.py, double precision), z-scored, argmax class.
 * Weights: int32 magic 0x414E4F31, K, C; float32 mu[K], sd[K], W[K][C], b[C]. */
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

#define D 64
#define K 10

static void features(const unsigned char *xi, double *f) {
    double x[D], srt[D], m = 0.0;
    for (int i = 0; i < D; i++) { x[i] = (double)xi[i]; m += x[i]; }
    m /= D;
    double mx1 = 0.0, mx2 = 0.0, m1 = 0.0, m2abs = 0.0;
    for (int i = 0; i < D - 1; i++) {
        double a = x[i + 1] - x[i];
        double aa = fabs(a); m1 += aa; if (aa > mx1) mx1 = aa;
    }
    for (int i = 0; i < D - 2; i++) {
        double a = x[i + 2] - 2.0 * x[i + 1] + x[i];
        double aa = fabs(a); m2abs += aa; if (aa > mx2) mx2 = aa;
    }
    f[0] = mx1; f[1] = mx2; f[2] = m1 / (D - 1); f[9] = m2abs / (D - 2);
    double a1 = 0.0, a2 = 0.0;
    for (int i = 0; i < 32; i++) a1 += x[i];
    for (int i = 32; i < D; i++) a2 += x[i];
    f[3] = fabs(a2 / 32.0 - a1 / 32.0);
    for (int i = 0; i < D; i++) srt[i] = x[i];
    qsort(srt, D, sizeof(double), cmpd);
    double med = (srt[31] + srt[32]) / 2.0;
    double mad = 0.0, mdev = 0.0;
    for (int i = 0; i < D; i++) {
        double aa = fabs(x[i] - med);
        mad += aa; if (aa > mdev) mdev = aa;
    }
    f[4] = mad / D; f[5] = mdev;
    int zc1 = 0, zc2 = 0;
    for (int i = 0; i < D - 1; i++) {
        int p = x[i] > m, q = x[i + 1] > m;
        if (p != q) { if (i < 31) zc1++; else if (i >= 32) zc2++; }
    }
    f[6] = zc1 > zc2 ? zc1 - zc2 : zc2 - zc1;
    double r2 = 0.0, rmax = 0.0;
    for (int i = 1; i < D - 1; i++) {
        double r = x[i] - (x[i - 1] + x[i] + x[i + 1]) / 3.0;
        r2 += r * r; if (fabs(r) > rmax) rmax = fabs(r);
    }
    f[7] = sqrt(r2 / (D - 2)); f[8] = rmax;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x414E4F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int kk = hd[1], C = hd[2];
    if (kk != K || C != 2 || nw != 12L + 4L * (2 * K + K * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 3), *sd = mu + K;
    const float *W = sd + K, *b = W + (long)K * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[K];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        double s[2];
        for (int c = 0; c < C; c++) {
            s[c] = b[c];
            for (int j = 0; j < K; j++) s[c] += (f[j] - mu[j]) / sd[j] * W[(long)j * C + c];
        }
        unsigned char best = 0;
        if (s[1] > s[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```