```hypothesis
Family: label-handfeat — weighted logistic regression on 14 robust hand-crafted shape features of the 64-byte window (level, spread, extrema, first/second-difference stats, first-vs-second-half mean/sd/zero-crossing shifts, max deviation from a rolling median-3, and max/sd residual from a least-squares line), trained with class-balanced weights.
Why: the anomalies are structural (single spike, level shift, frequency change) and each is nearly a linear separator in these features (huge max-residual for spikes, split-mean diff for level shifts, split zero-crossing/frequency stats for frequency changes), while byte-level linear/MLP families must learn them implicitly from 64*256 table entries with only ~4000 examples. Few parameters + engineered invariances should generalize better than label-linear; cost per item is ~14 feature passes over 64 bytes, comparable or cheaper than a 64x256x2 table walk.
Falsification: if dev accuracy of this family is <= label-linear's dev accuracy on the same split (or equal with higher ns/item), the family does not earn its place.
```

```python
"""label-handfeat: class-balanced logistic regression on hand-crafted window shape features.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features are computed in float64 from dequantized bytes (x = b*8/255 - 4), identical formulas in infer.c.
Weights file: int32 magic 0x48464C31, nf, C; float32 mu[nf], sd[nf], W[nf*C] (row-major feature-major),
b[C]. Output = argmax over standardized features (first max wins)."""
import json, struct, sys

import numpy as np

SEED, EPOCHS, LR, L2 = 1, 800, 0.03, 1e-3
MAGIC = 0x48464C31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    n = x.shape[0]
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    a, b = x[:, :32], x[:, 32:]
    med = np.median(x, axis=1, keepdims=True)
    # rolling median of 3: edges use duplicated endpoint, interior uses the triple
    pad = np.concatenate([x[:, :1], x, x[:, -1:]], axis=1)
    r3 = np.median(np.stack([pad[:, :-2], pad[:, 1:-1], pad[:, 2:]], axis=0), axis=0)
    t = np.arange(64) - 31.5
    tt = float((t * t).sum())
    slope = ((x - x.mean(axis=1, keepdims=True)) * t).sum(axis=1) / tt
    resid = x - x.mean(axis=1, keepdims=True) - slope[:, None] * t
    zc = (x[:, 1:] * x[:, :-1] < 0).mean(axis=1)
    zc1 = (a[:, 1:] * a[:, :-1] < 0).mean(axis=1)
    zc2 = (b[:, 1:] * b[:, :-1] < 0).mean(axis=1)
    F = np.column_stack([
        x.mean(1), x.std(1), x.min(1), x.max(1),
        np.abs(x - med).max(1),
        np.abs(d1).mean(1), np.abs(d1).max(1), np.abs(d2).max(1),
        np.abs(a.mean(1) - b.mean(1)),
        np.abs(a.std(1) - b.std(1)),
        np.abs(zc1 - zc2),
        np.abs(r3).max(1),
        np.abs(resid).max(1), resid.std(1),
    ])
    return F


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    F = features(X)
    nf = F.shape[1]
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    W = np.zeros((nf, C))
    b = np.zeros(C)
    n = len(y)
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    wts = 0.5 * n / np.maximum(cnt[y], 1.0)  # balanced class weights
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for step in range(1, EPOCHS + 1):
        S = Z @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        Pw = P * wts[:, None]
        Pw[np.arange(n), y] -= wts
        gW = Z.T @ Pw / n + L2 * W
        gb = Pw.mean(0)
        for (p, g, m, v) in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            p -= LR * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
    out = struct.pack("<2i", MAGIC, nf) + struct.pack("<i", C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-handfeat: ./infer weights.bin in.rec N
 * Recomputes the 14 shape features per 64-byte window (formulas match train.py, float64),
 * standardizes with stored mu/sd, argmax over C scores. Output: one byte class per record.
 * Weights: int32 magic 0x48464C31, nf, C; float32 mu[nf], sd[nf], W[nf*C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static double med3(double a, double b, double c) {
    if (a > b) { double t = a; a = b; b = t; }
    if (b > c) b = c;
    return b > a ? b : a;
}

static int cmpd(const void *x, const void *y) {
    double a = *(const double *)x, b = *(const double *)y;
    return a < b ? -1 : a > b ? 1 : 0;
}

static int nf, C;
static double *mu, *sd, *W, *b;

static void features(const unsigned char *xi, double *F) {
    double x[64];
    for (int j = 0; j < 64; j++) x[j] = xi[j] * 8.0 / 255.0 - 4.0;
    double mean = 0, mn = x[0], mx = x[0];
    for (int j = 0; j < 64; j++) { mean += x[j]; if (x[j] < mn) mn = x[j]; if (x[j] > mx) mx = x[j]; }
    mean /= 64.0;
    double var = 0;
    for (int j = 0; j < 64; j++) var += (x[j] - mean) * (x[j] - mean);
    double sdv = sqrt(var / 64.0);
    double maxdev = 0;
    double cp[64]; memcpy(cp, x, sizeof(cp)); qsort(cp, 64, sizeof(double), cmpd);
    double med = 0.5 * (cp[31] + cp[32]);
    for (int j = 0; j < 64; j++) { double d = fabs(x[j] - med); if (d > maxdev) maxdev = d; }
    double ad1 = 0, md1 = 0, md2 = 0;
    for (int j = 0; j < 63; j++) { double d = fabs(x[j + 1] - x[j]); ad1 += d; if (d > md1) md1 = d; }
    ad1 /= 63.0;
    for (int j = 0; j < 62; j++) { double d = fabs(x[j + 2] - 2 * x[j + 1] + x[j]); if (d > md2) md2 = d; }
    double ma = 0, mb = 0;
    for (int j = 0; j < 32; j++) { ma += x[j]; mb += x[j + 32]; }
    ma /= 32.0; mb /= 32.0;
    double va = 0, vb = 0;
    for (int j = 0; j < 32; j++) { va += (x[j] - ma) * (x[j] - ma); vb += (x[j + 32] - mb) * (x[j + 32] - mb); }
    double sa = sqrt(va / 32.0), sb = sqrt(vb / 32.0);
    double zc = 0, zc1 = 0, zc2 = 0;
    for (int j = 0; j < 63; j++) if (x[j] * x[j + 1] < 0) zc += 1.0;
    zc /= 63.0;
    for (int j = 0; j < 31; j++) { if (x[j] * x[j + 1] < 0) zc1 += 1.0; if (x[j + 32] * x[j + 33] < 0) zc2 += 1.0; }
    zc1 /= 31.0; zc2 /= 31.0;
    double mr3 = 0;
    for (int j = 0; j < 64; j++) {
        double lo = j == 0 ? x[0] : x[j - 1], hi = j == 63 ? x[63] : x[j + 1];
        double d = fabs(med3(lo, x[j], hi));
        if (d > mr3) mr3 = d;
    }
    double tt = 0, ty = 0, tmean = 0;
    double tv[64];
    for (int j = 0; j < 64; j++) { tv[j] = (double)j - 31.5; tt += tv[j] * tv[j]; tmean += tv[j]; }
    (void)tmean;
    for (int j = 0; j < 64; j++) ty += tv[j] * (x[j] - mean);
    double slope = ty / tt;
    double sres = 0, mres = 0;
    double res[64];
    for (int j = 0; j < 64; j++) { res[j] = x[j] - mean - slope * tv[j]; sres += res[j] * res[j]; if (fabs(res[j]) > mres) mres = fabs(res[j]); }
    double sdres = sqrt(sres / 64.0);
    F[0] = mean; F[1] = sdv; F[2] = mn; F[3] = mx;
    F[4] = maxdev; F[5] = ad1; F[6] = md1; F[7] = md2;
    F[8] = fabs(ma - mb); F[9] = fabs(sa - sb); F[10] = fabs(zc1 - zc2);
    F[11] = mr3; F[12] = mres; F[13] = sdres;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x48464C31) { fprintf(stderr, "bad weights\n"); return 3; }
    nf = hd[1]; C = hd[2];
    if (nf < 1 || nf > MAXF || C < 1 || C > 256 ||
        nw != 12 + 4L * (nf + nf + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *fw = (const float *)(hd + 3);
    mu = malloc(sizeof(double) * nf); sd = malloc(sizeof(double) * nf);
    W = malloc(sizeof(double) * nf * C); b = malloc(sizeof(double) * C);
    for (int j = 0; j < nf; j++) { mu[j] = fw[j]; sd[j] = fw[nf + j]; }
    for (int j = 0; j < nf * C; j++) W[j] = fw[2 * nf + j];
    for (int c = 0; c < C; c++) b[c] = fw[2 * nf + (long)nf * C + c];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[MAXF], S[256];
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, F);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < nf; j++) s += W[(long)j * C + c] * ((F[j] - mu[j]) / sd[j]);
            S[c] = s;
        }
        int best = 0;
        for (int c = 1; c < C; c++) if (S[c] > S[best]) best = c;
        out1 = (unsigned char)best;
        put_rec(stdout, &out1, 1);
    }
    return 0;
}
```