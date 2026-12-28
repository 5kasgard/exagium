```hypothesis
Family: label-resid (robust-residual descriptor linear model). Instead of per-byte lookup tables, each 64-sample window is reduced to a fixed vector of 12 anomaly-sensitive statistics of the dequantized signal: mean, std, first/second-difference mean and max, deviation from the median (max, mean, and max/mean ratio), concentration of the largest 3 first-differences, and residuals from a least-squares line (max, mean). Spikes give huge median/line residuals with high concentration; level shifts inflate line residuals over half the window; frequency changes inflate difference energy and lower smoothness. A logistic regression on these standardized features should separate the 10% anomalous windows better than a linear model on raw z-scored bytes, because the raw-byte linear model must learn the sinusoid shape implicitly while these features isolate the anomaly signature directly. If dev accuracy does not exceed label-linear (or cost per item is not clearly lower), the descriptor set is missing the discriminative signal and the family fails.
```
```python
"""label-resid: robust-residual descriptors + logistic regression for 64-byte window anomaly labels.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG use in training)
Each window is dequantized to floats, reduced to 12 statistics (see feats()), standardized, and classified
by softmax logistic regression trained with full-batch Adam (fixed iterations, L2).
weights.bin: int32 magic 0x52455331, F (n features), C (classes); float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x52455331
ITERS, LR, L2 = 6000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    d1 = np.diff(v, axis=1)
    d2 = np.diff(v, 2, axis=1)
    med = np.median(v, axis=1, keepdims=True)
    r = np.abs(v - med)
    j = np.arange(v.shape[1], dtype=np.float64)
    jc = j - j.mean()
    slope = (v * jc[None, :]).sum(1) / (jc * jc).sum()
    lin = v.mean(1)[:, None] + slope[:, None] * jc[None, :]
    lr = np.abs(v - lin)
    a1 = np.abs(d1)
    m1 = a1.mean(1)
    top3 = np.sort(a1, axis=1)[:, -3:].sum(1)
    F = np.stack([
        v.mean(1), v.std(1),
        m1, a1.max(1),
        np.abs(d2).mean(1), np.abs(d2).max(1),
        r.max(1), r.mean(1), r.max(1) / (r.mean(1) + 1e-6),
        top3 / (3.0 * m1 + 1e-9),
        lr.max(1), lr.mean(1),
    ], axis=1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(X)
    n = F.shape[0]
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    W = np.zeros((F.shape[1], C), np.float64)
    b = np.zeros(C, np.float64)
    Y = np.eye(C)[y]
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, ITERS + 1):
        S = Z @ W + b
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, F.shape[1], C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-resid: ./infer weights.bin in.rec N
 * Recomputes the 12 robust-residual descriptors per 64-byte window, standardizes with stored
 * mu/sd, and takes the argmax class (first max wins).
 * weights.bin: int32 magic 0x52455331, F, C; float32 mu[F], sd[F], W[F][C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 4096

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
    return (x > y) - (x < y);
}

/* 12 descriptors of a d-sample window in v[]. */
static void descriptors(const double *v, int d, double *F) {
    double mean = 0.0;
    for (int i = 0; i < d; i++) mean += v[i];
    mean /= d;
    double var = 0.0;
    for (int i = 0; i < d; i++) var += (v[i] - mean) * (v[i] - mean);
    double std = sqrt(var / d);
    double m1 = 0.0, max1 = 0.0, m2 = 0.0, max2 = 0.0;
    double t1 = 0.0, t2 = 0.0, t3 = 0.0; /* top-3 |first differences| */
    for (int i = 0; i + 1 < d; i++) {
        double a = fabs(v[i + 1] - v[i]);
        m1 += a;
        if (a > max1) max1 = a;
        if (a > t3) { t3 = t2; t2 = t1; t1 = a; } else if (a > t2) { t2 = t1; t1 = a; } else if (a > t1) t1 = a;
        if (i + 2 < d) {
            double b = fabs(v[i + 2] - 2.0 * v[i + 1] + v[i]);
            m2 += b;
            if (b > max2) max2 = b;
        }
    }
    int nd1 = d - 1, nd2 = d - 2;
    m1 = nd1 ? m1 / nd1 : 0.0;
    m2 = nd2 ? m2 / nd2 : 0.0;
    /* median (insertion sort into scratch) */
    static double scratch[MAXD];
    memcpy(scratch, v, sizeof(double) * d);
    for (int i = 1; i < d; i++) {
        double x = scratch[i]; int j = i - 1;
        while (j >= 0 && scratch[j] > x) { scratch[j + 1] = scratch[j]; j--; }
        scratch[j + 1] = x;
    }
    double med = d & 1 ? scratch[d / 2] : 0.5 * (scratch[d / 2 - 1] + scratch[d / 2]);
    double rm = 0.0, rmax = 0.0;
    for (int i = 0; i < d; i++) {
        double a = fabs(v[i] - med);
        rm += a;
        if (a > rmax) rmax = a;
    }
    rm /= d;
    /* least-squares line residual */
    double jm = (d - 1) / 2.0, sx = 0.0, sxx = 0.0;
    for (int i = 0; i < d; i++) { double x = i - jm; sx += x; sxx += x * x; }
    double sy = 0.0, sxy = 0.0;
    for (int i = 0; i < d; i++) { sy += v[i]; sxy += (i - jm) * v[i]; }
    double slope = sxy / sxx, inter = sy / d;
    double lm = 0.0, lmax = 0.0;
    for (int i = 0; i < d; i++) {
        double a = fabs(v[i] - (inter + slope * (i - jm)));
        lm += a;
        if (a > lmax) lmax = a;
    }
    lm /= d;
    F[0] = mean; F[1] = std;
    F[2] = m1; F[3] = max1;
    F[4] = m2; F[5] = max2;
    F[6] = rmax; F[7] = rm; F[8] = rmax / (rm + 1e-6);
    F[9] = (t1 + t2 + t3) / (3.0 * m1 + 1e-9);
    F[10] = lmax; F[11] = lm;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x52455331) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F < 1 || F > 4096 || C < 1 || C > 256 ||
        nw != 12 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 3), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[MAXD], f[4096], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k > MAXD) { fprintf(stderr, "record too long\n"); return 3; }
        for (int j = 0; j < (int)k; j++) v[j] = xi[j] / 255.0 * 8.0 - 4.0;
        descriptors(v, (int)k, f);
        for (int c = 0; c < C; c++) sc[c] = b[c];
        for (int j = 0; j < F; j++) {
            double z = (f[j] - mu[j]) / sd[j];
            for (int c = 0; c < C; c++) sc[c] += z * W[(long)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```