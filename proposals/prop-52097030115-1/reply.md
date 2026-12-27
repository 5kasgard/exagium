```hypothesis
Family: label-anofeatlin — an engineered anomaly-feature linear model. Decode each 64-byte window to floats, subtract a 5-wide moving-average baseline to get residuals, and build a 137-dim feature vector: 64 residuals, 62 second differences (spike + frequency-change signatures), plus 11 window statistics (|r| sums/max/min/rms, half-window mean gap for level shifts, d1/d2 rms and max, outlier count). A class-weighted softmax logistic head is trained on these with Adam.
Why: prior evidence says anomfeat features reach 0.975 at 8789 inst/item and feat-mlp on such features 0.986; a linear head on standardized features should match label-linear's accuracy (0.9595) or better at similar or lower cost, since inference is just feature computation (~1500 ops) plus a 137x2 dot product, far below label-linear's 64x256 table walk.
Falsification: if dev accuracy stays at or below label-linear's 0.9595, the engineered features are not capturing the injected anomaly types better than raw-byte lookup tables.
```
```python
"""label-anofeatlin: engineered anomaly features + class-weighted softmax logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features per 64-byte window (float64): v = x*8/255-4; b = 5-wide moving average (shrinking edges);
r = v - b (64); d2 = second differences of v (62); 11 stats: sum|r|, max r, min r, rms(r),
|mean(v[:32])-mean(v[32:])|, rms(d2), max|d2|, rms(d1), max|d1|, max|r|, count(|r|>2*rms(r)).
Features standardized with train mean/sd; balanced-weight softmax trained with Adam (full batch).
Weights: int32 magic 0x414E4632, D, C; float32 mu[D], sd[D], W[D][C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC, SEED, LR, L2, ITERS = 0x414E4632, 1, 0.02, 1e-4, 3000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    n, d = X.shape
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    b = np.zeros_like(v)
    for k in range(-2, 3):
        idx = np.clip(np.arange(d) + k, 0, d - 1)
        b += v[:, idx]
    cnt = np.array([min(2, i) + min(2, d - 1 - i) + 1 for i in range(d)], dtype=np.float64)
    b /= cnt
    r = v - b
    d1 = np.diff(v, axis=1)
    d2 = np.diff(d1, axis=1)
    rms_r = np.sqrt((r * r).mean(axis=1))
    stats = np.stack([
        np.abs(r).sum(axis=1),
        r.max(axis=1),
        r.min(axis=1),
        rms_r,
        np.abs(v[:, :32].mean(axis=1) - v[:, 32:].mean(axis=1)),
        np.sqrt((d2 * d2).mean(axis=1)),
        np.abs(d2).max(axis=1),
        np.sqrt((d1 * d1).mean(axis=1)),
        np.abs(d1).max(axis=1),
        np.abs(r).max(axis=1),
        (np.abs(r) > 2.0 * rms_r[:, None]).sum(axis=1).astype(np.float64),
    ], axis=1)
    return np.concatenate([r, d2, stats], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    F = features(X)
    D = F.shape[1]
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    w = np.where(y == 1, n / (2.0 * max(1, (y == 1).sum())), n / (2.0 * max(1, (y == 0).sum())))
    w = w[:, None]
    rng = np.random.default_rng(SEED)
    W = np.zeros((D, C))
    b = np.zeros(C)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    b1c, b2c, eps = 0.9, 0.999, 1e-8
    for t in range(1, ITERS + 1):
        S = Z @ W + b
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) * w / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(axis=0)
        mW = b1c * mW + (1 - b1c) * gW
        vW = b2c * vW + (1 - b2c) * gW * gW
        mb = b1c * mb + (1 - b1c) * gb
        vb = b2c * vb + (1 - b2c) * gb * gb
        W -= LR * (mW / (1 - b1c ** t)) / (np.sqrt(vW / (1 - b2c ** t)) + eps)
        b -= LR * (mb / (1 - b1c ** t)) / (np.sqrt(vb / (1 - b2c ** t)) + eps)
    out = struct.pack("<4i", MAGIC, D, C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeatlin: engineered anomaly features + linear head. ./infer weights.bin in.rec N
 * Reads N 64-byte records, computes the same features as train.py (double precision),
 * standardizes with stored mean/sd, scores both classes, writes the argmax byte.
 * Format: int32 magic 0x414E4632, D, C, 0; float32 mu[D], sd[D], W[D*C], b[C]. */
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

/* feature layout: 64 residuals, 62 second differences, 11 stats -> D = 137 */
static void features(const unsigned char *x, double *f, int D) {
    double v[64], b[64], r[64], d1[63], d2[62];
    for (int i = 0; i < 64; i++) v[i] = x[i] * (8.0 / 255.0) - 4.0;
    for (int i = 0; i < 64; i++) {
        double s = 0; int c = 0;
        for (int k = -2; k <= 2; k++) { int j = i + k; if (j >= 0 && j < 64) { s += v[j]; c++; } }
        b[i] = s / c; r[i] = v[i] - b[i];
    }
    for (int i = 0; i < 63; i++) d1[i] = v[i + 1] - v[i];
    for (int i = 0; i < 62; i++) d2[i] = d1[i + 1] - d1[i];
    int p = 0;
    for (int i = 0; i < 64; i++) f[p++] = r[i];
    for (int i = 0; i < 62; i++) f[p++] = d2[i];
    double mr2 = 0, s0 = 0, mx = -1e30, mn = 1e30, mxabs = 0;
    for (int i = 0; i < 64; i++) {
        mr2 += r[i] * r[i]; s0 += fabs(r[i]);
        if (r[i] > mx) mx = r[i];
        if (r[i] < mn) mn = r[i];
        if (fabs(r[i]) > mxabs) mxabs = fabs(r[i]);
    }
    mr2 /= 64.0;
    double rmsr = sqrt(mr2);
    double mv = 0;
    for (int i = 0; i < 32; i++) mv += v[i];
    mv /= 32.0;
    double mv2 = 0;
    for (int i = 32; i < 64; i++) mv2 += v[i];
    mv2 /= 32.0;
    double md22 = 0, md2 = 0;
    for (int i = 0; i < 62; i++) { md22 += d2[i] * d2[i]; if (fabs(d2[i]) > md2) md2 = fabs(d2[i]); }
    md22 /= 62.0;
    double md12 = 0, md1 = 0;
    for (int i = 0; i < 63; i++) { md12 += d1[i] * d1[i]; if (fabs(d1[i]) > md1) md1 = fabs(d1[i]); }
    md12 /= 63.0;
    double outn = 0;
    for (int i = 0; i < 64; i++) if (fabs(r[i]) > 2.0 * rmsr) outn += 1.0;
    f[p++] = s0; f[p++] = mx; f[p++] = mn; f[p++] = rmsr;
    f[p++] = fabs(mv - mv2);
    f[p++] = sqrt(md22); f[p++] = md2;
    f[p++] = sqrt(md12); f[p++] = md1;
    f[p++] = mxabs; f[p++] = outn;
    (void)D; /* caller guarantees D == 137 */
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4632) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], C = hd[2];
    if (D != 137 || C != 2 || nw != 16 + 4L * (2L * D + (long)D * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + D, *W = sd + D, *b = W + (long)D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * D);
    double *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, f, D);
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int j = 0; j < D; j++) {
            double z = (f[j] - (double)mu[j]) / (double)sd[j];
            for (int c = 0; c < C; c++) s[c] += z * (double)W[(long)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```