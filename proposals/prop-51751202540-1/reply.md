```hypothesis
Family: label-feat-logreg — a fixed set of 12 interpretable anomaly features (half-window mean shift, max deviation from mean/median, first/second-difference statistics, half-window std/sign-change asymmetry, range, edge-mean shift, total variation) fed to an L2-regularized logistic regression trained by deterministic IRLS (numpy only, no RNG at all).

Why it should do well: the three injected anomaly types (spike, level shift, frequency change) are each captured almost directly by one or two features (max|b-median| for spikes, |mean(half1)-mean(half2)| for level shifts, difference-energy/std asymmetry for frequency changes), so a linear model on these features should separate the classes far better than label-linear's per-byte lookup table, which must learn such statistics implicitly from 64*256 inputs with only ~380 positive examples.

Cost: inference is O(d) doubles per item with no large table loads, so ns/item should be at or below label-linear.

What would show it does not work: if dev accuracy is at or below the label-linear score (or the majority floor ~89.5%), the feature set misses the anomaly geometry and the family should be dropped; if IRLS diverges or the weights are not byte-reproducible, the fallback is plain gradient descent on the same features.
```

```python
"""label-feat-logreg: 12 handcrafted anomaly features + L2 logistic regression (IRLS).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
Weights: int32 magic 0x464C4631, int32 F, C; float64 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x464C4631
LAM, ITERS = 1.0, 30


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    b = X.astype(np.float64)
    d = np.diff(b, axis=1)                      # (n,63)
    d2 = np.diff(b, n=2, axis=1)                # (n,62)
    m = b.mean(axis=1, keepdims=True)
    med = np.median(b, axis=1, keepdims=True)
    m1 = b[:, :32].mean(axis=1)
    m2 = b[:, 32:].mean(axis=1)
    s1 = b[:, :32].std(axis=1)
    s2 = b[:, 32:].std(axis=1)
    d1 = d[:, :31]
    de = d[:, 31:]
    sd1 = d1.std(axis=1)
    sd2 = de.std(axis=1)
    sg = lambda a: (a > 0).astype(np.int64) - (a < 0).astype(np.int64)
    sc1 = (np.diff(sg(d1), axis=1) != 0).sum(axis=1)
    sc2 = (np.diff(sg(de), axis=1) != 0).sum(axis=1)
    F = np.column_stack([
        np.abs(m1 - m2),
        np.abs(b - m).max(axis=1),
        np.abs(d).max(axis=1),
        np.abs(d1.mean(axis=1) - de.mean(axis=1)),
        np.abs(sc1 - sc2).astype(np.float64),
        np.abs(s1 - s2),
        np.abs(d2).max(axis=1),
        b.max(axis=1) - b.min(axis=1),
        np.abs(b[:, :16].mean(axis=1) - b[:, 48:].mean(axis=1)),
        np.abs(sd1 - sd2),
        np.abs(b - med).max(axis=1),
        np.abs(d).mean(axis=1),
    ])
    return F


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]
    C = 2
    F = features(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    A = np.column_stack([Z, np.ones(n)])        # (n, F+1), last col bias
    w = np.zeros(A.shape[1])
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(A @ w)))
        p = np.clip(p, 1e-9, 1 - 1e-9)
        r = np.clip(p * (1 - p), 1e-6, None)
        g = A.T @ (y - p)
        H = (A.T * r) @ A
        reg = np.eye(A.shape[1]) * LAM
        reg[-1, -1] = 0.0                       # don't penalize bias
        step = np.linalg.solve(H + reg, g)
        w = w + step
    W = w[:-1].reshape(-1, C) if False else np.column_stack([-w[:-1] * 0.0 + 0.0, w[:-1]])
    # class 0 score = -s? no: use explicit per-class scores s_c = b_c + z.W_c
    Wc = np.column_stack([np.zeros(w[:-1].shape), w[:-1]])   # s0 = 0, s1 = z.w
    b0 = 0.0
    b1 = w[-1]
    out = struct.pack("<4i", MAGIC, F.shape[1], 0, C)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += Wc.astype("<f8").tobytes()
    out += struct.pack("<2d", b0, b1)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-feat-logreg: ./infer weights.bin in.rec N
 * Recomputes the 12 features in double and scores s1 > 0 vs s0 = 0.
 * Weights: int32 magic 0x464C4631, int32 F, C; float64 mu[F], sd[F], W[F][C], b[2]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 12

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

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double mean(const double *v, int n) {
    double s = 0; for (int i = 0; i < n; i++) s += v[i]; return s / n;
}

static double sstd(const double *v, int n) {
    double m = mean(v, n), s = 0;
    for (int i = 0; i < n; i++) { double e = v[i] - m; s += e * e; }
    return sqrt(s / n);
}

static double smaxabs(const double *v, int n) {
    double m = 0; for (int i = 0; i < n; i++) { double a = fabs(v[i]); if (a > m) m = a; }
    return m;
}

static void compute_features(const unsigned char *xb, double *F) {
    double b[64], d[63], d2[62];
    for (int i = 0; i < 64; i++) b[i] = (double)xb[i];
    for (int i = 0; i < 63; i++) d[i] = b[i + 1] - b[i];
    for (int i = 0; i < 62; i++) d2[i] = d[i + 1] - d[i];
    double m = mean(b, 64);
    double bs[64]; memcpy(bs, b, sizeof(bs)); qsort(bs, 64, sizeof(double), cmp_d);
    double med = 0.5 * (bs[31] + bs[32]);
    double m1 = mean(b, 32), m2 = mean(b + 32, 32);
    double s1 = sstd(b, 32), s2 = sstd(b + 32, 32);
    double sd1 = sstd(d, 31), sd2 = sstd(d + 31, 32);
    int sg1[31], sg2[32];
    for (int i = 0; i < 31; i++) sg1[i] = (d[i] > 0) - (d[i] < 0);
    for (int i = 0; i < 32; i++) sg2[i] = (d[31 + i] > 0) - (d[31 + i] < 0);
    int sc1 = 0, sc2 = 0;
    for (int i = 0; i < 30; i++) if (sg1[i] != sg1[i + 1]) sc1++;
    for (int i = 0; i < 31; i++) if (sg2[i] != sg2[i + 1]) sc2++;
    double me1 = mean(d, 31), me2 = mean(d + 31, 32);
    double bmin = b[0], bmax = b[0];
    for (int i = 1; i < 64; i++) { if (b[i] < bmin) bmin = b[i]; if (b[i] > bmax) bmax = b[i]; }
    double m3 = mean(b, 16), m4 = mean(b + 48, 16);
    double tv = 0; for (int i = 0; i < 63; i++) tv += fabs(d[i]); tv /= 63.0;
    F[0] = fabs(m1 - m2);
    F[1] = smaxabs((double[]){0}, 0), F[1] = 0;
    for (int i = 0; i < 64; i++) { double a = fabs(b[i] - m); if (a > F[1]) F[1] = a; }
    F[2] = smaxabs(d, 63);
    F[3] = fabs(me1 - me2);
    F[4] = fabs((double)(sc1 - sc2));
    F[5] = fabs(s1 - s2);
    F[6] = smaxabs(d2, 62);
    F[7] = bmax - bmin;
    F[8] = fabs(m3 - m4);
    F[9] = fabs(sd1 - sd2);
    F[10] = 0;
    for (int i = 0; i < 64; i++) { double a = fabs(b[i] - med); if (a > F[10]) F[10] = a; }
    F[11] = tv;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, &(int32_t){0x464C4631}, 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t F = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    int32_t H = wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24;
    int32_t C = wb[12] | wb[13] << 8 | wb[14] << 16 | wb[15] << 24;
    if (F != NF || H != 0 || C != 2 || nw != 16 + 8L * (2 * NF + NF * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 16), *sd = mu + NF;
    const double *W = sd + NF, *bb = W + (long)NF * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double feat[NF], z[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        double s1 = bb[1];
        for (int f = 0; f < NF; f++) {
            z[f] = (feat[f] - mu[f]) / sd[f];
            s1 += z[f] * W[(long)f * C + 1];
        }
        unsigned char best = s1 > 0.0 ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```