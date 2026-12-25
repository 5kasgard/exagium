```hypothesis
Family: label-resfeat-logit — robust residual features + balanced logistic regression.
Anomalies here are local events (spike, level shift, frequency change) on a smooth sinusoid, so the signal lives in
robust local residuals r_j = x_j - median(neighborhood), first/second differences, and global residual statistics
(std, max abs, level-shift difference). These handcrafted features make the anomaly nearly linearly separable,
unlike raw byte tables which must learn the sinusoid shape from scratch. Class balance (10% positives) is handled
by weighting positives; the decision threshold is tuned on the tuning split (last 20% of train.in) for accuracy.
Cost is tiny (~250 arithmetic ops per item, no tables) so it should match or beat label-linear at far lower
instructions per item. Failure mode: if the checker's anomalies are best captured by global shape context rather
than local residuals, dev accuracy will fall below label-linear and the family should be dropped.
```

```python
"""Residual-feature logistic regression for the anomaly task (label-resfeat-logit).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: fixed seeds, single process)
Features per 64-byte window (F=196): r_j = x_j - lower-median of the clipped 5-wide neighbourhood (64),
first differences d1 (63), second differences d2 (62), and 7 global stats: std(r), max|r|, max|d1|, std(d1),
max|d2|, std(d2), |mean(second half) - mean(first half)|. Z-scored; balanced logistic regression trained with
full-batch Adam; the decision threshold is tuned on the last 20% of train rows (tuning split), then the model is
finalized on all of train. Weights format: int32 magic 0x414E4631, int32 F, float32 mu[F], sd[F], w[F], b, thr."""
import json, struct, sys

import numpy as np

SEED, ITERS, LR, L2 = 1, 500, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def lower_median(a):
    # lower order statistic (index (w-1)//2) of each row; matches infer.c exactly
    k = (a.shape[1] - 1) // 2
    return np.partition(a, k, axis=1)[:, k]


def features(X):
    x = X.astype(np.float64)
    r = np.empty_like(x)
    for j in range(64):
        lo, hi = max(0, j - 2), min(64, j + 3)
        r[:, j] = x[:, j] - lower_median(x[:, lo:hi])
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    g = np.stack([r.std(1), np.abs(r).max(1), np.abs(d1).max(1), d1.std(1),
                  np.abs(d2).max(1), d2.std(1),
                  np.abs(x[:, 32:].mean(1) - x[:, :32].mean(1))], axis=1)
    return np.concatenate([r, d1, d2, g], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]
    F = features(X[:1]).shape[1]
    Fx = features(X)
    mu = Fx.mean(0)
    sd = Fx.std(0)
    sd[sd == 0] = 1.0
    Z = (Fx - mu) / sd

    npos = y.sum()
    wpos = (n - npos) / max(npos, 1.0)
    sw = np.where(y == 1, wpos, 1.0)

    rng = np.random.default_rng(SEED)
    w = rng.normal(0, 0.01, F)
    b = 0.0
    m = np.zeros(F)
    v = np.zeros(F)
    mb = vb = 0.0
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        e = (p - y) * sw / n
        gw = Z.T @ e + L2 * w
        gb = e.sum()
        m = 0.9 * m + 0.1 * gw
        v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)

    # threshold tuning on the tuning split: last 20% of train rows, file order
    ts = int(n * 0.8)
    pt = 1.0 / (1.0 + np.exp(-(Z[ts:] @ w + b)))
    yt = y[ts:]
    cands = np.unique(pt)
    best_thr, best_acc = cands[0], -1.0
    for thr in cands:
        acc = ((pt > thr) == (yt == 1)).mean()
        if acc > best_acc:
            best_acc, best_thr = acc, thr

    out = struct.pack("<2i", 0x414E4631, F)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes() + w.astype("<f4").tobytes()
    out += struct.pack("<2f", float(b), float(best_thr))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Residual-feature logistic regression for the anomaly task: ./infer weights.bin in.rec N
 * Each input record is 64 bytes; output is one byte 0/1. Weights format: see train.py
 * (int32 magic 0x414E4631, int32 F=196, float32 mu[F], sd[F], w[F], float32 b, thr). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define MAGIC 0x414E4631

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

/* lower median (order statistic (m-1)/2) of the clipped 5-wide window around j */
static double low_med(const double *x, int j) {
    double b[5]; int m = 0;
    for (int i = j - 2; i <= j + 2; i++)
        if (i >= 0 && i < D) b[m++] = x[i];
    for (int a = 1; a < m; a++) { double v = b[a]; int c = a - 1;
        while (c >= 0 && b[c] > v) { b[c + 1] = b[c]; c--; } b[c + 1] = v; }
    return b[(m - 1) / 2];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4);
    if (magic != MAGIC || F != 196 || nw != 8 + 4L * (3L * F + 2)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 8), *sd = mu + F, *w = sd + F;
    float bf, tf;
    memcpy(&bf, w + F, 4); memcpy(&tf, w + F + 1, 4);
    double b = bf, thr = tf;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[196], r[D], d1[D - 1], d2[D - 2], sm[D];
    unsigned char out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double s1 = 0, s2 = 0;
        for (int j = 0; j < D; j++) { sm[j] = xi[j]; s1 += sm[j]; if (j >= 32) s2 += sm[j]; }
        for (int j = 0; j < D; j++) r[j] = sm[j] - low_med(sm, j);
        for (int j = 0; j < D - 1; j++) d1[j] = sm[j + 1] - sm[j];
        for (int j = 0; j < D - 2; j++) d2[j] = sm[j + 2] - 2.0 * sm[j + 1] + sm[j];
        double sr = 0, sd1 = 0, sd2 = 0;
        double ar = 0, ad1 = 0, ad2 = 0;
        for (int j = 0; j < D; j++)     { sr += r[j] * r[j];  double a = fabs(r[j]);  if (a > ar) ar = a; }
        for (int j = 0; j < D - 1; j++) { sd1 += d1[j] * d1[j]; double a = fabs(d1[j]); if (a > ad1) ad1 = a; }
        for (int j = 0; j < D - 2; j++) { sd2 += d2[j] * d2[j]; double a = fabs(d2[j]); if (a > ad2) ad2 = a; }
        int o = 0;
        for (int j = 0; j < D; j++) f[o++] = r[j];
        for (int j = 0; j < D - 1; j++) f[o++] = d1[j];
        for (int j = 0; j < D - 2; j++) f[o++] = d2[j];
        f[o++] = sqrt(sr / D); f[o++] = ar;
        f[o++] = ad1; f[o++] = sqrt(sd1 / (D - 1));
        f[o++] = ad2; f[o++] = sqrt(sd2 / (D - 2));
        f[o++] = fabs(s2 / 32.0 - s1 / 32.0);
        double s = b;
        for (int j = 0; j < F; j++) s += (double)w[j] * (f[j] - (double)mu[j]) / (double)sd[j];
        out = (s > thr) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```