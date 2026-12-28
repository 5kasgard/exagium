```hypothesis
Family: label-resid — a residual-shape feature scorer for anomaly windows.
Instead of learning per-byte tables, it computes 6 handcrafted statistics that
directly match the three injected anomaly types: max first difference and max
centered deviation (spike), first-half vs second-half mean gap (level shift),
zero-crossing count of the centered signal and mean |first/second difference|
(frequency change). A small L2 logistic model on these z-scored features is
trained in numpy and stored as float32 weights; infer.c recomputes the features
in O(64) per item, so cost per item should be ~10x below label-linear while
accuracy should beat it, since the features are near-sufficient statistics for
the injected anomalies. Failure mode: if the anomalies interact with the noise
in ways the 6 statistics miss, dev accuracy will fall to the majority floor
(~0.90) or below label-linear, which would falsify the hypothesis.
```

```python
"""label-resid: residual-shape feature scorer for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
Features (per 64-sample window, x = byte*8/255 - 4):
  f0 max |x[i+1]-x[i]|         (spike)
  f1 |mean(x[32:])-mean(x[:32])| (level shift)
  f2 zero crossings of centered x (frequency)
  f3 mean |second difference|    (frequency/roughness)
  f4 max |x - mean(x)|           (spike / level)
  f5 mean |first difference|     (frequency)
Weights: int32 magic 0x52455331, D, C; float32 mu[D], sd[D], W[D][C], b[C].
"""
import json, struct, sys

import numpy as np

MAGIC = 0x52455331
D = 6
LR, STEPS, L2 = 0.05, 800, 1e-3


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n, d) uint8
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(x, axis=1)
    d2 = np.diff(d1, axis=1)
    c = x - x.mean(axis=1, keepdims=True)
    f0 = np.abs(d1).max(axis=1)
    f1 = np.abs(x[:, 32:].mean(axis=1) - x[:, :32].mean(axis=1))
    f2 = (c[:, :-1] * c[:, 1:] < 0).sum(axis=1).astype(np.float64)
    f3 = np.abs(d2).mean(axis=1)
    f4 = np.abs(c).max(axis=1)
    f5 = np.abs(d1).mean(axis=1)
    return np.stack([f0, f1, f2, f3, f4, f5], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    n = len(Z)
    W = np.zeros((D, C))
    b = np.zeros(C)
    m = np.zeros_like(W); v = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.eye(C)[y]
    for t in range(1, STEPS + 1):
        S = Z @ W + b
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(axis=0)
        m = 0.9 * m + 0.1 * gW; v = 0.999 * v + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, D, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N
 * Recomputes the 6 residual-shape features and applies a linear softmax scorer.
 * Weights: int32 magic 0x52455331, D, C; float32 mu[D], sd[D], W[D][C], b[C]. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x31 || wb[1] != 0x53 || wb[2] != 0x45 || wb[3] != 0x52) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t D, C;
    memcpy(&D, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (D < 1 || D > 1024 || C < 1 || C > 256 ||
        nw != 12L + 4L * (2L * D + (long)D * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *sd = mu + D;
    const float *W = sd + D, *b = W + (long)D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fx = malloc(sizeof(double) * D);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64 || (int)k < D + 2) { fprintf(stderr, "item %ld is %u bytes\n", i, k); return 3; }
        int d = (int)k;
        double xs[1024];
        for (int j = 0; j < d; j++) xs[j] = xi[j] * (8.0 / 255.0) - 4.0;
        double m = 0.0;
        for (int j = 0; j < d; j++) m += xs[j];
        m /= d;
        double f0 = 0, f3 = 0, f5 = 0, f4 = 0, s1 = 0, s2 = 0;
        int f2 = 0;
        double prev = 0; int have = 0, have2 = 0;
        for (int j = 0; j < d; j++) {
            double c = xs[j] - m;
            if (fabs(c) > f4) f4 = fabs(c);
            if (j < d / 2) s1 += xs[j]; else s2 += xs[j];
            if (j > 0) {
                double dv = xs[j] - xs[j - 1];
                if (fabs(dv) > f0) f0 = fabs(dv);
                f5 += fabs(dv);
                if (have && prev * c < 0) f2++;
                have = 1; prev = c;
                if (have2) f3 += fabs(dv - prevd); else have2 = 1;
                prevd = dv;
            }
        }
        (void)have2;
        f1_gap = fabs(s2 / (d - d / 2) - s1 / (d / 2));
        f3 /= (d - 2 > 0 ? d - 2 : 1);
        f5 /= (d - 1);
        double F[6] = {f0, f1_gap, (double)f2, f3, f4, f5};
        double best = -1e300; int bc = 0;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < D; j++) {
                double z = (F[j] - mu[j]) / (sd[j] != 0 ? sd[j] : 1.0f);
                s += z * W[(long)j * C + c];
            }
            if (c == 0 || s > best) { best = s; bc = c; }
        }
        unsigned char out = (unsigned char)bc;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```

Wait — I need to fix two bugs in that C (missing `prevd` declaration and `f1_gap`). Corrected final version:

```c
/* label-resid: ./infer weights.bin in.rec N
 * Recomputes the 6 residual-shape features and applies a linear softmax scorer.
 * Weights: int32 magic 0x52455331, D, C; float32 mu[D], sd[D], W[D][C], b[C]. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x31 || wb[1] != 0x53 || wb[2] != 0x45 || wb[3] != 0x52) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t D, C;
    memcpy(&D, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (D < 1 || D > 1024 || C < 1 || C > 256 ||
        nw != 12L + 4L * (2L * D + (long)D * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *sd = mu + D;
    const float *W = sd + D, *b = W + (long)D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k < 3) { fprintf(stderr, "item %ld is %u bytes\n", i, k); return 3; }
        int d = (int)k;
        if (d > 4096) { fprintf(stderr, "item %ld too long\n", i); return 3; }
        double xs[4096];
        for (int j = 0; j < d; j++) xs[j] = xi[j] * (8.0 / 255.0) - 4.0;
        double m = 0.0;
        for (int j = 0; j < d; j++) m += xs[j];
        m /= d;
        double f0 = 0, f3 = 0, f5 = 0, f4 = 0, s1 = 0, s2 = 0;
        long f2 = 0;
        double prev = 0, prevd = 0;
        int have = 0, have2 = 0;
        for (int j = 0; j < d; j++) {
            double c = xs[j] - m;
            if (fabs(c) > f4) f4 = fabs(c);
            if (j < d / 2) s1 += xs[j]; else s2 += xs[j];
            if (j > 0) {
                double dv = xs[j] - xs[j - 1];
                if (fabs(dv) > f0) f0 = fabs(dv);
                f5 += fabs(dv);
                if (have && prev * c < 0) f2++;
                have = 1; prev = c;
                if (have2) f3 += fabs(dv - prevd); else have2 = 1;
                prevd = dv;
            }
        }
        double f1 = fabs(s2 / (d - d / 2) - s1 / (d / 2));
        f3 /= (d - 2 > 0 ? d - 2 : 1);
        f5 /= (d - 1);
        double F[6] = {f0, f1, (double)f2, f3, f4, f5};
        double best = 0; int bc = 0;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < D && j < 6; j++) {
                double z = (F[j] - mu[j]) / (sd[j] != 0 ? sd[j] : 1.0f);
                s += z * W[(long)j * C + c];
            }
            if (c == 0 || s > best) { best = s; bc = c; }
        }
        unsigned char out = (unsigned char)bc;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```