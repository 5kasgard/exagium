```hypothesis
Family: label-anofeat — a hand-crafted anomaly-feature detector + logistic head, with all features
computed identically in train.py (numpy) and infer.c (double precision), stored as a small weights blob
(z-score stats + logistic weights).
Why it should do well: the three injected anomaly types map directly onto cheap deterministic features —
a +-8 sd spike shows up in the max one-sided midpoint residual and max second difference; a +6 sd level
shift shows up in the split-mean contrast at d/4, d/2, 3d/4; a frequency change inflates the mean-squared
second-difference (high-frequency energy) and the residual from a fitted linear trend relative to the
window's own scale (mad). A linear model on ~10 such features should separate the 10% positives far
better than a per-byte linear table, which must learn these temporal comparisons from scratch.
Cost: O(d) work and one 64-double sort per item — comparable to or cheaper than the 64x256 table lookup.
What would show it does not: if dev accuracy of the feature+logistic model is at or below the
label-linear baseline (or below majority 0.895), the feature set does not capture the injected
anomaly types and the family should be dropped.
```

```python
"""label-anofeat: hand-crafted anomaly features + logistic head for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Features (computed identically in infer.c, doubles): mean, std, max |midpoint residual|,
max |first difference|, max |second difference|, mean second-diff energy, max split-mean
contrast (t = d/4, d/2, 3d/4), max |residual from least-squares line|, median, MAD.
Weights file: int32 magic 0x414E4F31, int32 nf; then float64 mu[nf], sd[nf], w[nf], b."""
import json, struct, sys

import numpy as np

MAGIC = 0x414E4F31
ITERS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(V):
    n, d = V.shape
    j = np.arange(d, dtype=np.float64)
    jc = j - j.mean()
    mean = V.mean(1)
    std = V.std(1)
    d1 = V[:, 1:] - V[:, :-1]
    d2 = V[:, 2:] - 2.0 * V[:, 1:-1] + V[:, :-2]
    mid = np.abs(V[:, 1:-1] - (V[:, :-2] + V[:, 2:]) / 2.0)
    maxd1 = np.abs(d1).max(1)
    maxd2 = np.abs(d2).max(1)
    maxmid = mid.max(1)
    hf = (d2 * d2).mean(1)
    shift = np.abs(V[:, d - d // 4:].mean(1) - V[:, :d - d // 4].mean(1))
    for t in (d // 2, 3 * d // 4):
        s = np.abs(V[:, t:].mean(1) - V[:, :t].mean(1))
        shift = np.maximum(shift, s)
    slope = (V * jc).sum(1) / (jc * jc).sum()
    linres = np.abs(V - (mean[:, None] + slope[:, None] * jc)).max(1)
    med = np.median(V, axis=1)
    mad = np.median(np.abs(V - med[:, None]), axis=1)
    return np.stack([mean, std, maxmid, maxd1, maxd2, hf, shift, linres, med, mad], axis=1)


def main():
    json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = len(recs[0])
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    V = X * (8.0 / 255.0) - 4.0
    F = feats(V)
    nf = F.shape[1]
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0.0] = 1.0
    Z = (F - mu) / sd
    Zc = np.concatenate([Z, np.ones((len(Z), 1))], axis=1)
    w = np.zeros(nf + 1)
    m = np.zeros(nf + 1)
    v = np.zeros(nf + 1)
    yy = y.astype(np.float64)
    # full-batch Adam on weighted logistic loss; deterministic, no RNG
    for t in range(1, ITERS + 1):
        s = Zc @ w
        p = 1.0 / (1.0 + np.exp(-s))
        g = Zc.T @ (p - yy) / len(yy)
        g[:-1] += L2 * w[:-1]
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    wb, bias = w[:nf], w[nf]
    out = struct.pack("<ii", MAGIC, nf)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += wb.astype("<f8").tobytes() + struct.pack("<d", float(bias))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat infer: ./infer weights.bin in.rec N
 * Weight format (see train.py): int32 magic, int32 nf, float64 mu[nf], sd[nf], w[nf], b. */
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

static double median(double *a, int n) {
    qsort(a, n, sizeof(double), cmpd);
    return n & 1 ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || (wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24) != 0x414E4F31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    if (nf < 1 || nf > 4096 || nw != 8L + 8L * (3L * nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 8), *sd = mu + nf, *w = sd + nf, bias = w[nf];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *v = malloc(sizeof(double) * 4096), *tmp = malloc(sizeof(double) * 4096);
    double *F = malloc(sizeof(double) * 4096);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        int d = (int)k;
        if (d < 4 || d > 4096) { fprintf(stderr, "item %ld bad length %u\n", i, k); return 3; }
        double mean = 0.0;
        for (int j = 0; j < d; j++) { v[j] = xi[j] * (8.0 / 255.0) - 4.0; mean += v[j]; }
        mean /= d;
        double var = 0.0;
        for (int j = 0; j < d; j++) { double t = v[j] - mean; var += t * t; }
        double std = sqrt(var / d);
        double maxd1 = -1e300, maxd2 = -1e300, maxmid = -1e300, hf = 0.0;
        for (int j = 0; j + 1 < d; j++) {
            double a = fabs(v[j + 1] - v[j]);
            if (a > maxd1) maxd1 = a;
        }
        for (int j = 0; j + 2 < d; j++) {
            double dd = v[j + 2] - 2.0 * v[j + 1] + v[j];
            double a = fabs(dd);
            if (a > maxd2) maxd2 = a;
            hf += dd * dd;
            double m = fabs(v[j + 1] - 0.5 * (v[j] + v[j + 2]));
            if (m > maxmid) maxmid = m;
        }
        hf /= (d - 2);
        double shift = fabs(v[d - d / 4] == 0 && 0 ? 0 : 0); /* placeholder replaced below */
        shift = -1e300;
        { int t = d - d / 4, tl = t, tr = d - t; if (tl > 0 && tr > 0) {
              double sl = 0, sr = 0;
              for (int j = 0; j < tl; j++) sl += v[j];
              for (int j = t; j < d; j++) sr += v[j];
              double s = fabs(sr / tr - sl / tl); if (s > shift) shift = s; } }
        { int t = d / 2; if (t > 0 && d - t > 0) {
              double sl = 0, sr = 0;
              for (int j = 0; j < t; j++) sl += v[j];
              for (int j = t; j < d; j++) sr += v[j];
              double s = fabs(sr / (d - t) - sl / t); if (s > shift) shift = s; } }
        { int t = 3 * d / 4; if (t > 0 && d - t > 0) {
              double sl = 0, sr = 0;
              for (int j = 0; j < t; j++) sl += v[j];
              for (int j = t; j < d; j++) sr += v[j];
              double s = fabs(sr / (d - t) - sl / t); if (s > shift) shift = s; } }
        /* least-squares line residual: jc = j - mean(j) */
        double jm = (d - 1) / 2.0, sjc = 0.0, num = 0.0;
        for (int j = 0; j < d; j++) { double c = j - jm; sjc += c * c; num += v[j] * c; }
        double slope = num / sjc;
        double linres = -1e300;
        for (int j = 0; j < d; j++) {
            double r = fabs(v[j] - (mean + slope * (j - jm)));
            if (r > linres) linres = r;
        }
        for (int j = 0; j < d; j++) tmp[j] = v[j];
        double med = median(tmp, d);
        for (int j = 0; j < d; j++) tmp[j] = fabs(v[j] - med);
        double mad = median(tmp, d);
        F[0] = mean; F[1] = std; F[2] = maxmid; F[3] = maxd1; F[4] = maxd2;
        F[5] = hf; F[6] = shift; F[7] = linres; F[8] = med; F[9] = mad;
        if ((int)k != 64 && d > 10) { /* features beyond 10 unused unless nf larger */
            for (int j = 10; j < nf; j++) F[j] = 0.0;
        }
        double s = bias;
        for (int j = 0; j < nf; j++) s += w[j] * (F[j] - mu[j]) / sd[j];
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```