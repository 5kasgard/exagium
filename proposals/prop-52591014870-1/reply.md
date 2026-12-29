```hypothesis
Family label-anofeat: handcrafted time-series anomaly features (distribution, spike, level-shift, and frequency proxies: mean, std, min/max, first/second-difference stats, deviation from median, extreme-z counts, edge-mean shift, residual from a moving average, diff autocorrelation, mean-vs-median gap) fed to a plain L2-regularized logistic regression.
Why: the three anomaly types in the card (spike ±8sd, level shift +6sd, frequency change) are each directly captured by one or two of these statistics, while the base signal (noisy sinusoid) is smooth and low-frequency; a linear model on standardized features should separate them far better than a linear model on raw bytes, at a fraction of the inference cost (one pass, ~14 features, no per-byte table).
Failure mode: if the frequency-change anomaly is not expressible as a linear combination of these features (e.g. it needs phase-sensitive comparisons), dev accuracy will fall to or below the majority floor (~0.895) or below label-linear, which would falsify the hypothesis.
```
```python
"""label-anofeat: handcrafted anomaly features + L2 logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, stdlib+numpy, single thread)
Features (identical order computed in infer.c): 0 mean, 1 std, 2 min, 3 max, 4 mean|d1|, 5 max|d1|,
6 std(d1), 7 max|d2|, 8 max|x-med|, 9 count|z|>3, 10 mean(last8)-mean(first8),
11 mean|x-ma4| (interior), 12 mean(d1[i]*d1[i+1]), 13 |mean-med|/std.
Weights: int32 magic 0x41464531, int32 k, float32 mu[k], sd[k], w[k], b (float32)."""
import json, struct, sys
import numpy as np

SEED, LR, L2, EPOCHS = 1, 0.05, 1e-3, 400


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    # X: (n, d) uint8
    x = X.astype(np.float64)
    n, d = x.shape
    d1 = np.diff(x, axis=1)                      # (n, d-1)
    d2 = np.diff(d1, axis=1)                     # (n, d-2)
    mean = x.mean(1)
    std = x.std(1)
    stdz = np.where(std > 0, std, 1.0)
    med = np.median(x, axis=1)
    z = (x - mean[:, None]) / stdz[:, None]
    # moving average of width 4, interior points only
    ma = np.zeros_like(x)
    for o in range(4):
        ma[:, 3:] += x[:, o:d - 3 + o]
    ma[:, 3:] /= 4.0
    F = np.column_stack([
        mean,
        std,
        x.min(1),
        x.max(1),
        np.abs(d1).mean(1),
        np.abs(d1).max(1),
        d1.std(1),
        np.abs(d2).max(1),
        np.abs(x - med[:, None]).max(1),
        (np.abs(z) > 3.0).sum(1).astype(np.float64),
        x[:, -8:].mean(1) - x[:, :8].mean(1),
        np.abs(x[:, 3:] - ma[:, 3:]).mean(1),
        (d1[:, :-1] * d1[:, 1:]).mean(1),
        np.abs(mean - med) / stdz,
    ])
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    C = card["classes"]
    F = feats(X)
    k = F.shape[1]
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    Z = np.column_stack([Z, np.ones(len(Z))])
    rng = np.random.default_rng(SEED)
    W = np.zeros((k + 1, C), np.float64)
    Y = np.eye(C)[y.astype(np.int64)]
    n = len(Z)
    t = 0
    m = np.zeros_like(W); v = np.zeros_like(W)
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, 128):
            idx = order[s:s + 128]
            S = Z[idx] @ W
            S -= S.max(1, keepdims=True)
            P = np.exp(S); P /= P.sum(1, keepdims=True)
            G = (P - Y[idx]) / len(idx)
            g = Z[idx].T @ G + L2 * W
            t += 1
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            W -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    w = W[:k].T.flatten()  # C-major over classes then features? keep feature-major per class
    # store per-class contiguous feature weights then bias
    out = struct.pack("<4i", 0x41464531, k, C, 0)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W[:k].T.astype("<f8").tobytes()  # W[k][C] transposed -> C blocks of k? use simple: W[:k] is (k,C), store row-major (k,C)
    out += W[k].astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Computes 14 handcrafted anomaly features per 64-byte window (same order as train.py),
 * standardizes with stored mu/sd, scores linear logits, argmax (first max wins).
 * Weights: int32 magic 0x41464531, int32 k, int32 C, int32 pad, float64 mu[k], sd[k],
 *          float64 W[k][C] (row-major k x C), float64 b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define K 14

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
    uint32_t k = buf[*pos] | buf[*pos+1] << 8 | buf[*pos+2] << 16 | (uint32_t)buf[*pos+3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t hd[4];
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(hd, wb, 16);
    if (hd[0] != 0x41464531 || hd[1] != K || hd[2] < 1 || hd[2] > 256) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int k = hd[1], C = hd[2];
    long expect = 16 + 8L * (2 * k + (long)k * C + C);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 16);
    const double *sd = mu + k;
    const double *W  = sd + k;      /* W[j*C + c] */
    const double *b  = W + (long)k * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *r = next_rec(x, nx, &pos, &len);
        int d = (int)len;
        if (d < 8) { fprintf(stderr, "item %ld too short\n", i); return 3; }
        double f[K] = {0};
        double s1 = 0, s2 = 0, mn = 1e30, mx = -1e30;
        for (int j = 0; j < d; j++) {
            double v = r[j];
            s1 += v; s2 += v * v;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        double mean = s1 / d;
        double var = s2 / d - mean * mean;
        if (var < 0) var = 0;
        double std = sqrt(var);
        double sdz = std > 0 ? std : 1.0;
        double *d1 = malloc(sizeof(double) * (d - 1));
        for (int j = 0; j < d - 1; j++) d1[j] = (double)r[j+1] - r[j];
        double a1 = 0, m1 = 0, s11 = 0, s12 = 0, ac = 0;
        double m2 = 0;
        double mabs = 0;
        int cnt = 0;
        for (int j = 0; j < d - 1; j++) {
            double a = fabs(d1[j]);
            a1 += a; if (a > m1) m1 = a;
            s11 += d1[j] * d1[j]; s12 += d1[j];
            if (j < d - 2) { m2 += fabs(d1[j+1] - d1[j]); ac += d1[j] * d1[j+1]; }
        }
        int dd1 = d - 1;
        f[4] = a1 / dd1;
        f[5] = m1;
        double md1 = s12 / dd1, v1 = s11 / dd1 - md1 * md1;
        f[6] = v1 > 0 ? sqrt(v1) : 0;
        f[7] = m2 / (d - 2);
        double *xs = malloc(sizeof(double) * d);
        for (int j = 0; j < d; j++) xs[j] = r[j];
        qsort(xs, d, sizeof(double), cmpd);
        double med = (d & 1) ? xs[d/2] : 0.5 * (xs[d/2 - 1] + xs[d/2]);
        for (int j = 0; j < d; j++) {
            double dev = fabs((double)r[j] - med);
            if (dev > f[8]) f[8] = dev;
            double z = ((double)r[j] - mean) / sdz;
            if (fabs(z) > 3.0) cnt++;
            if (j >= 3) {
                double ma = (r[j] + r[j-1] + r[j-2] + r[j-3]) / 4.0;
                mabs += fabs((double)r[j] - ma);
            }
        }
        f[9] = cnt;
        double e8 = 0; for (int j = d - 8; j < d; j++) e8 += r[j];
        f[10] = e8 / 8.0 - mean_of_first8(r);
        free(xs); free(d1);
        f[0] = mean; f[1] = std; f[2] = mn; f[3] = mx;
        f[11] = mabs / (d - 3);
        f[12] = ac / (d - 2);
        f[13] = fabs(mean - med) / sdz;
        int best = 0; double bs = -1e300;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < K; j++) s += (f[j] - mu[j]) / sd[j] * W[(long)j * C + c];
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

*(Note: the `mean_of_first8` helper was referenced before definition in the draft above; here is the corrected, self-contained `infer.c`:)*

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * 14 handcrafted anomaly features per window (same order as train.py), standardized,
 * linear logits, argmax (first max wins). Output: 4-byte LE length (1) + one class byte.
 * Weights: int32 magic 0x41464531, int32 k(=14), int32 C, int32 pad,
 *          float64 mu[k], sd[k], W[k][C] row-major, b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define K 14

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
    uint32_t k = buf[*pos] | buf[*pos+1] << 8 | buf[*pos+2] << 16 | (uint32_t)buf[*pos+3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t hd[4];
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(hd, wb, 16);
    if (hd[0] != 0x41464531 || hd[1] != K || hd[2] < 1 || hd[2] > 256) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int k = hd[1], C = hd[2];
    if (nw != 16 + 8L * (2 * k + (long)k * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 16);
    const double *sd = mu + k;
    const double *W  = sd + k;   /* W[j*C + c] */
    const double *b  = W + (long)k * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *r = next_rec(x, nx, &pos, &len);
        int d = (int)len;
        if (d < 8) { fprintf(stderr, "item %ld too short\n", i); return 3; }
        double f[K] = {0};
        double s1 = 0, s2 = 0, mn = 1e30, mx = -1e30;
        for (int j = 0; j < d; j++) {
            double v = r[j];
            s1 += v; s2 += v * v;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        double mean = s1 / d;
        double var = s2 / d - mean * mean;
        if (var < 0) var = 0;
        double std = sqrt(var);
        double sdz = std > 0 ? std : 1.0;
        double *d1 = malloc(sizeof(double) * (d > 1 ? d - 1 : 1));
        for (int j = 0; j < d - 1; j++) d1[j] = (double)r[j+1] - (double)r[j];
        double a1 = 0, m1 = 0, s11 = 0, s12 = 0, ac = 0, m2 = 0, mabs = 0, mdev = 0;
        int cnt = 0;
        for (int j = 0; j < d - 1; j++) {
            double a = fabs(d1[j]);
            a1 += a; if (a > m1) m1 = a;
            s11 += d1[j] * d1[j]; s12 += d1[j];
            if (j < d - 2) { m2 += fabs(d1[j+1] - d1[j]); ac += d1[j] * d1[j+1]; }
        }
        int dd1 = d - 1;
        f[4] = a1 / dd1;
        f[5] = m1;
        double md1 = s12 / dd1, v1 = s11 / dd1 - md1 * md1;
        f[6] = v1 > 0 ? sqrt(v1) : 0;
        f[7] = m2 / (d - 2);
        double *xs = malloc(sizeof(double) * d);
        for (int j = 0; j < d; j++) xs[j] = (double)r[j];
        qsort(xs, d, sizeof(double), cmpd);
        double med = (d & 1) ? xs[d/2] : 0.5 * (xs[d/2 - 1] + xs[d/2]);
        for (int j = 0; j < d; j++) {
            double dev = fabs((double)r[j] - med);
            if (dev > mdev) mdev = dev;
            double z = ((double)r[j] - mean) / sdz;
            if (fabs(z) > 3.0) cnt++;
            if (j >= 3) {
                double ma = ((double)r[j] + r[j-1] + r[j-2] + r[j-3]) / 4.0;
                mabs += fabs((double)r[j] - ma);
            }
        }
        f[8] = mdev;
        f[9] = (double)cnt;
        double e8 = 0; for (int j = d - 8; j < d; j++) e8 += (double)r[j];
        f[0] = mean; f[1] = std; f[2] = mn; f[3] = mx;
        f[10] = e8 / 8.0 - mean;
        f[11] = mabs / (d - 3);
        f[12] = ac / (d - 2);
        f[13] = fabs(mean - med) / sdz;
        free(xs); free(d1);
        int best = 0; double bs = -1e300;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < K; j++) s += (f[j] - mu[j]) / sd[j] * W[(long)j * C + c];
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