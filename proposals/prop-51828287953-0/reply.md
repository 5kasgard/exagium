```hypothesis
Family: label-robfeat — deterministic robust-statistics features (median/MAD-style residuals, top-|residual| magnitudes, max second difference, sliding 8-sample mean jump, best split-point mean shift, per-half zero-crossing rates) fed to a softmax classifier, exported as feature tables so infer.c recomputes features from raw bytes.
Why: the three anomaly types are exactly what these statistics isolate — spikes give huge top-|residual| and second differences, level shifts give large sliding-mean jumps and split-mean shifts, frequency changes change per-half zero-crossing rates — while normal sinusoids keep them small and smooth. A linear model on 12 well-chosen features should beat a 64*256-table linear model that must discover temporal structure from raw bytes, and inference is far cheaper (12 features vs 64 table lookups * classes).
Falsification: if dev accuracy of label-robfeat is below label-linear's, or equal with no instruction-count reduction per item, the feature family does not transfer and should be dropped.
```
```python
"""Robust-feature family for label tasks with fixed-size byte items (label-robfeat).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, single thread)
Features per window (computed identically in infer.c): median-centred residuals -> top-3 |residual|,
mean|r|, std, mean|d1|, max|second difference|, max jump of sliding 8-sample means, max split-point
mean shift, zero-crossing counts of (y - median) in each half and their difference. Standardised,
then softmax trained full-batch with Adam (lr 0.05, L2 1e-4, 3000 steps).
Weights: int32 magic 0x52534631, NF, H(=0), C; float32 mu[NF], sd[NF], W[NF][C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x52534631
ITERS, LR, L2 = 3000, 0.05, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Y):
    n, d = Y.shape
    y = Y.astype(np.float64)
    med = np.median(y, axis=1, keepdims=True)
    r = y - med
    ar = np.abs(r)
    srt = np.sort(ar, axis=1)
    d1 = np.abs(np.diff(y, axis=1)).mean(axis=1)
    d2 = np.abs(y[:, 2:] - 2 * y[:, 1:-1] + y[:, :-2]).max(axis=1)
    c = np.cumsum(y, axis=1)
    m8 = (c[:, 7:] - np.concatenate([np.zeros((n, 1)), c[:, :-8]], axis=1)) / 8.0
    shift = np.abs(np.diff(m8, axis=1)).max(axis=1)
    tot = c[:, -1:]
    j = np.arange(1, d)
    left = c[:, :-1] / j
    right = (tot - c[:, :-1]) / (d - j)
    split = np.abs(left - right).max(axis=1)
    s = y > med
    zc = (s[:, 1:] != s[:, :-1]).sum(axis=1)
    zl = zc[:, :d // 2].sum(axis=1).astype(np.float64)
    zr = zc[:, d // 2:].sum(axis=1).astype(np.float64)
    F = [srt[:, -1], srt[:, -2], srt[:, -3], ar.mean(axis=1), r.std(axis=1),
         d1, d2, shift, split, np.abs(zl - zr), zl, zr]
    return np.stack(F, axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    F = feats(X)
    NF = F.shape[1]
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    Z1 = np.concatenate([Z, np.ones((len(Z), 1))], axis=1)
    W = np.zeros((NF + 1, C))
    m = np.zeros_like(W); v = np.zeros_like(W)
    n = len(y)
    for t in range(1, ITERS + 1):
        S = Z1 @ W
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(n), y] -= 1.0
        G = Z1.T @ P / n
        G[:-1] += L2 * W[:-1]
        m = 0.9 * m + 0.1 * G
        v = 0.999 * v + 0.001 * G * G
        W -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, NF, 0, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W[:-1].astype("<f4").tobytes() + W[-1].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Robust-feature family (label-robfeat): ./infer weights.bin in.rec N
 * Recomputes the 12 robust features per record (see train.py), standardises with stored mu/sd,
 * scores with stored linear weights, writes one class byte per record.
 * Format: int32 magic 0x52534631, NF, H(=0), C; float32 mu[NF], sd[NF], W[NF][C], b[C]. */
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

static void sort_asc(double *a, int n) {
    for (int i = 1; i < n; i++) {
        double v = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; j--; }
        a[j + 1] = v;
    }
}

#define MAXD 512

static void feats(const unsigned char *xb, int d, double *F) {
    double y[MAXD], a[MAXD], med, mar = 0, mr = 0, mr2 = 0;
    if (d < 3 || d > MAXD) { fprintf(stderr, "bad record length\n"); exit(3); }
    for (int j = 0; j < d; j++) y[j] = xb[j];
    for (int j = 0; j < d; j++) a[j] = y[j];
    sort_asc(a, d);
    med = d % 2 ? a[d / 2] : (a[d / 2 - 1] + a[d / 2]) / 2.0;
    for (int j = 0; j < d; j++) {
        double r = y[j] - med;
        a[j] = fabs(r); mar += a[j]; mr += r; mr2 += r * r;
    }
    mar /= d; mr /= d; mr2 /= d;
    double sd = mr2 - mr * mr; sd = sd > 0 ? sqrt(sd) : 0.0;
    sort_asc(a, d);
    double top1 = a[d - 1], top2 = a[d - 2], top3 = a[d - 3];
    double d1m = 0;
    for (int j = 0; j + 1 < d; j++) d1m += fabs(y[j + 1] - y[j]);
    d1m /= d - 1;
    double d2m = 0;
    for (int j = 0; j + 2 < d; j++) {
        double v = fabs(y[j + 2] - 2 * y[j + 1] + y[j]);
        if (v > d2m) d2m = v;
    }
    double csum[MAXD + 1]; csum[0] = 0;
    for (int j = 0; j < d; j++) csum[j + 1] = csum[j] + y[j];
    double sh = 0;
    for (int j = 0; j + 9 <= d - 1 + 1 && j + 8 < d; j++) { /* windows [j,j+7] vs [j+1,j+8], j <= d-9 */
        if (j + 9 > d) break;
        double m0 = (csum[j + 8] - csum[j]) / 8.0, m1 = (csum[j + 9] - csum[j + 1]) / 8.0;
        double v = fabs(m1 - m0);
        if (v > sh) sh = v;
    }
    double sp = 0;
    for (int j = 1; j < d; j++) {
        double lm = csum[j] / j, rm = (csum[d] - csum[j]) / (double)(d - j);
        double v = fabs(lm - rm);
        if (v > sp) sp = v;
    }
    int half = d / 2, zl = 0, zr = 0;
    for (int j = 0; j + 1 < d; j++) {
        int c = ((y[j] > med) != (y[j + 1] > med));
        if (c) { if (j < half) zl++; else zr++; }
    }
    F[0] = top1; F[1] = top2; F[2] = top3; F[3] = mar; F[4] = sd;
    F[5] = d1m; F[6] = d2m; F[7] = sh; F[8] = sp;
    F[9] = fabs((double)zl - zr); F[10] = zl; F[11] = zr;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, NF, H, C;
    memcpy(&magic, wb, 4); memcpy(&NF, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != 0x52534631 || NF < 1 || NF > 64 || H != 0 || C < 2 || C > 256 ||
        nw != 16 + 4L * ((long)NF * (2 + C) + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + NF;
    const float *W = sd + NF, *b = W + (long)NF * C;
    int d = 64; /* feature-set assumes 64-sample windows; validated per record */
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[64];
    float sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        feats(xi, d, F);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < NF; j++) s += (double)((float)((F[j] - mu[j]) / sd[j])) * W[(long)j * C + c];
            sc[c] = (float)s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```