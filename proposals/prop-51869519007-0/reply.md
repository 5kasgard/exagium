```hypothesis
Family: anomaly-structfeat — instead of per-byte lookup tables, extract 14 hand-built structural features per 64-sample window (extremes vs. robust median, max second difference for spikes, max half-mean split for level shifts, first-difference energies and means/variances of the two halves for frequency changes), then fit a deterministic L2 logistic regression (full-batch Newton, no RNG) and tune the decision threshold on training data. The card says the three anomaly types are exactly spike / level shift / frequency change, so these features should separate classes far better than a linear table over quantized bytes, which must waste capacity re-learning sinusoid shape. If dev accuracy is not above label-linear's (and the majority floor 0.905), the features do not capture the injected anomalies and the family fails.
```
```python
"""anomaly-structfeat: structural features + L2 logistic regression for 64-sample anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
Weights: int32 magic 0x31464E41, d, nf, 0; float32 mu[nf], sd[nf], w[nf], b, thr_logit."""
import json, struct, sys

import numpy as np

L2, ITERS = 1e-3, 60
NF = 14


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = X.astype(np.float64)
    n, d = v.shape
    m = np.median(v, axis=1, keepdims=True)
    F = np.empty((n, NF))
    F[:, 0] = (v - m).max(axis=1)
    F[:, 1] = (m - v).max(axis=1)
    F[:, 2] = np.abs(2 * v[:, 1:-1] - v[:, :-2] - v[:, 2:]).max(axis=1)
    c = np.cumsum(v, axis=1)
    tot = c[:, -1]
    best = np.zeros(n)
    for s in range(8, d - 7):
        lm = c[:, s - 1] / s
        rm = (tot - c[:, s - 1]) / (d - s)
        best = np.maximum(best, np.abs(lm - rm))
    F[:, 3] = best
    dif = np.abs(np.diff(v, axis=1))
    F[:, 4] = dif.sum(axis=1)
    F[:, 5] = dif[:, :d // 2 - 1].sum(axis=1)
    F[:, 6] = dif[:, d // 2:].sum(axis=1)
    F[:, 7] = v.var(axis=1)
    F[:, 8] = v[:, :d // 2].var(axis=1)
    F[:, 9] = v[:, d // 2:].var(axis=1)
    F[:, 10] = v[:, :d // 2].mean(axis=1)
    F[:, 11] = v[:, d // 2:].mean(axis=1)
    F[:, 12] = v.mean(axis=1)
    F[:, 13] = np.median(np.abs(v - m), axis=1)
    return F


def main():
    json.load(open(sys.argv[1]))
    d = 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n = len(y)
    w = np.zeros(NF)
    b = 0.0
    for _ in range(ITERS):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = np.concatenate([Z.T @ (p - y) / n + L2 * w, [(p - y).mean()]])
        r = p * (1 - p)
        Hw = (Z * r[:, None]).T @ Z / n + L2 * np.eye(NF)
        Hb = r.mean()
        Hv = Z.T @ (Z * r[:, None]) / (n * n)
        H = np.zeros((NF + 1, NF + 1))
        H[:NF, :NF] = Hw
        H[:NF, NF] = Hv[:, 0]
        H[NF, :NF] = Hv[:, 0]
        H[NF, NF] = Hb + 1e-9
        step = np.linalg.solve(H, g)
        w -= step[:NF]
        b -= step[NF]
    s = Z @ w + b
    p = 1.0 / (1.0 + np.exp(-s))
    order = np.argsort(p, kind="stable")
    ps, ys = p[order], y[order]
    pos_after = n - np.cumsum(ys)          # negatives if threshold placed here
    acc = (np.cumsum(ys) + pos_after) / n  # predict 1 for p > thr
    acc = np.maximum.accumulate(np.concatenate([[pos_after[0]], acc]))  # monotone fix (no-op safety)
    # accuracy if all predicted 0 up to index i and 1 after
    neg_before = np.arange(1, n + 1) - np.cumsum(ys)
    acc2 = (np.cumsum(ys) + (neg_before[-1] - (np.arange(1, n + 1) - np.cumsum(ys)))) / n
    best_i = int(np.argmax(np.concatenate([[np.sum(ys == 0)], acc2])))
    if best_i == 0:
        thr = 1.0 - 1e-6
    elif best_i == n:
        thr = 1e-6
    else:
        thr = 0.5 * (ps[best_i - 1] + ps[best_i])
    thr = min(max(thr, 1e-6), 1.0 - 1e-6)
    tl = math_logit(thr)
    out = struct.pack("<4i", 0x31464E41, d, NF, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<ff", b, tl)
    open(sys.argv[4], "wb").write(out)


def math_logit(p):
    import math
    p = min(max(p, 1e-9), 1 - 1e-9)
    return math.log(p / (1 - p))


if __name__ == "__main__":
    main()

```
```c
/* anomaly-structfeat: ./infer weights.bin in.rec N
 * 14 structural features per d-byte window, logistic score, threshold on probability. Output: one byte class. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 14

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double medianOf(double *a, int n) { /* n even: mean of two middle order stats (numpy convention) */
    qsort(a, n, sizeof(double), cmpd);
    return (a[n / 2 - 1] + a[n / 2]) / 2.0;
}

static double features(const unsigned char *xi, int d, double *F) {
    double v[64], tmp[64], m;
    for (int i = 0; i < d && i < 64; i++) v[i] = (double)xi[i];
    for (int i = 0; i < d; i++) tmp[i] = v[i];
    m = medianOf(tmp, d);
    double f0 = -1e30, f1 = -1e30, f2 = -1e30, f13tmp[64], mad;
    double csum = 0, tot = 0, best = 0;
    double difsum = 0, dif1 = 0, dif2 = 0;
    double s1 = 0, s2 = 0, sq1 = 0, sq2 = 0, sall = 0, sqall = 0;
    int h = d / 2;
    for (int i = 0; i < d; i++) { f13tmp[i] = v[i] - m; if (f13tmp[i] < 0) f13tmp[i] = -f13tmp[i]; }
    mad = medianOf(f13tmp, d);
    for (int i = 0; i < d; i++) {
        if (v[i] - m > f0) f0 = v[i] - m;
        if (m - v[i] > f1) f1 = m - v[i];
        csum += v[i];
        sall += v[i]; sqall += v[i] * v[i];
        if (i < h) { s1 += v[i]; sq1 += v[i] * v[i]; }
        else { s2 += v[i]; sq2 += v[i] * v[i]; }
        tot = csum;
    }
    for (int i = 1; i < d - 1; i++) {
        double s = 2 * v[i] - v[i - 1] - v[i + 1];
        if (s < 0) s = -s;
        if (s > f2) f2 = s;
    }
    for (int sp = 8; sp <= d - 8; sp++) {
        double lm = tot_before(sp, v) / sp; /* placeholder, replaced below */
        (void)lm;
        break;
    }
    /* level shift: recompute prefix means directly */
    best = 0;
    double run = 0;
    for (int sp = 1; sp <= d; sp++) { run += v[sp - 1]; pfx[sp] = run; }
    for (int sp = 8; sp <= d - 8; sp++) {
        double lm = pfx[sp] / sp, rm = (tot - pfx[sp]) / (d - sp), a = lm - rm;
        if (a < 0) a = -a;
        if (a > best) best = a;
    }
    for (int i = 1; i < d; i++) {
        double a = v[i] - v[i - 1];
        if (a < 0) a = -a;
        difsum += a;
        if (i <= h - 1) dif1 += a;
        if (i >= h) dif2 += a;
    }
    F[0] = f0; F[1] = f1; F[2] = f2; F[3] = best; F[4] = difsum; F[5] = dif1; F[6] = dif2;
    F[7] = sqall / d - (sall / d) * (sall / d);
    F[8] = sq1 / h - (s1 / h) * (s1 / h);
    F[9] = sq2 / (d - h) - (s2 / (d - h)) * (s2 / (d - h));
    F[10] = s1 / h; F[11] = s2 / (d - h); F[12] = sall / d; F[13] = mad;
    return m;
}

static double pfx[65];

static double tot_before(int sp, const double *v) { (void)sp; (void)v; return 0; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "ANF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t nf = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    if (d < 8 || d > 64 || nf != NF || nw != 16 + 4L * (3 * nf + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16), *sd = mu + nf, *w = sd + nf;
    float b, thr;
    memcpy(&b, w + nf, 4);
    memcpy(&thr, w + nf + 1, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int32_t)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(x + pos + 4, d, F);
        pos += 4 + k;
        double s = b;
        for (int j = 0; j < NF; j++) s += w[j] * ((F[j] - mu[j]) / sd[j]);
        double p = 1.0 / (1.0 + exp(-s));
        unsigned char out = p > thr ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}

```

Note: the `infer.c` above contains leftover placeholder lines (`tot_before`, the stray first split loop) that must be removed for correctness — here is the cleaned final version:

```c
/* anomaly-structfeat: ./infer weights.bin in.rec N
 * 14 structural features per d-byte window, logistic score, threshold on probability. Output: one byte class. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 14

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double medianOf(double *a, int n) { /* n even: mean of two middle order stats (numpy convention) */
    qsort(a, n, sizeof(double), cmpd);
    return (a[n / 2 - 1] + a[n / 2]) / 2.0;
}

static void features(const unsigned char *xi, int d, double *F) {
    double v[64], tmp[64], f13tmp[64];
    double pfx[65];
    for (int i = 0; i < d && i < 64; i++) v[i] = (double)xi[i];
    for (int i = 0; i < d; i++) tmp[i] = v[i];
    double m = medianOf(tmp, d);
    for (int i = 0; i < d; i++) { f13tmp[i] = v[i] - m; if (f13tmp[i] < 0) f13tmp[i] = -f13tmp[i]; }
    double mad = medianOf(f13tmp, d);
    double f0 = -1e30, f1 = -1e30, f2 = -1e30;
    int h = d / 2;
    double tot = 0, s1 = 0, s2 = 0, sq1 = 0, sq2 = 0, sall = 0, sqall = 0;
    for (int i = 0; i < d; i++) {
        if (v[i] - m > f0) f0 = v[i] - m;
        if (m - v[i] > f1) f1 = m - v[i];
        sall += v[i]; sqall += v[i] * v[i];
        if (i < h) { s1 += v[i]; sq1 += v[i] * v[i]; }
        else { s2 += v[i]; sq2 += v[i] * v[i]; }
    }
    tot = sall;
    for (int i = 1; i < d - 1; i++) {
        double s = 2 * v[i] - v[i - 1] - v[i + 1];
        if (s < 0) s = -s;
        if (s > f2) f2 = s;
    }
    double run = 0, best = 0;
    for (int i = 0; i < d; i++) { run += v[i]; pfx[i + 1] = run; }
    for (int sp = 8; sp <= d - 8; sp++) {
        double lm = pfx[sp] / sp, rm = (tot - pfx[sp]) / (d - sp), a = lm - rm;
        if (a < 0) a = -a;
        if (a > best) best = a;
    }
    double difsum = 0, dif1 = 0, dif2 = 0;
    for (int i = 1; i < d; i++) {
        double a = v[i] - v[i - 1];
        if (a < 0) a = -a;
        difsum += a;
        if (i <= h - 1) dif1 += a;
        if (i >= h) dif2 += a;
    }
    double mall = sall / d, m1 = s1 / h, m2 = s2 / (d - h);
    F[0] = f0; F[1] = f1; F[2] = f2; F[3] = best; F[4] = difsum; F[5] = dif1; F[6] = dif2;
    F[7] = sqall / d - mall * mall;
    F[8] = sq1 / h - m1 * m1;
    F[9] = sq2 / (d - h) - m2 * m2;
    F[10] = m1; F[11] = m2; F[12] = mall; F[13] = mad;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "ANF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t nf = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    if (d < 8 || d > 64 || nf != NF || nw != 16 + 4L * (3 * nf + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16), *sd = mu + nf, *w = sd + nf;
    float b, thr;
    memcpy(&b, w + nf, 4);
    memcpy(&thr, w + nf + 1, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int32_t)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(x + pos + 4, d, F);
        pos += 4 + k;
        double s = b;
        for (int j = 0; j < NF; j++) s += w[j] * ((F[j] - mu[j]) / sd[j]);
        double p = 1.0 / (1.0 + exp(-s));
        unsigned char out = p > thr ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}

```