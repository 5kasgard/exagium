```hypothesis
Family: label-statfeat — handcrafted statistical anomaly features (linear-fit residual max/z, first/second
difference maxima, best-split mean shift, zero-crossing-rate change between halves, deviation from a moving
median, local-to-global variance ratio, range/std) fed to a balanced logistic classifier.
Why: the anomalies are strong, structured pointwise events (±8 sd spike, +6 sd level shift, frequency change),
so a handful of interpretable statistics should separate them far better than 64 per-byte linear table rows,
which must waste capacity learning waveform shape. Cost stays tiny: ~10 double-precision passes over 64 bytes.
Failure signature: if dev accuracy is at or below the label-linear score, the statistics miss the injected
anomaly types (e.g. frequency change not captured), and the family should be dropped.
Deterministic: no RNG, full-batch Adam; weights file validated by size in infer.c; features recomputed in C
with the same double-precision formulas as numpy.
```

```python
"""label-statfeat: statistical anomaly features + balanced logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
Weights: int32 magic 0x46455831, F (n features), C (classes), D (bytes/item);
float32 mu[F], invsd[F]; float32 W[F*C] row-major, b[C]."""
import json, math, struct, sys

import numpy as np

LR, ITERS, L2 = 0.05, 3000, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(V):
    n, d = V.shape
    t = np.arange(d, dtype=np.float64)
    dt = t - t.mean()
    st2 = (dt * dt).sum()
    vm = V.mean(1, keepdims=True)
    slope = (dt * (V - vm)).sum(1, keepdims=True) / st2
    R = V - vm - slope * dt
    f1 = np.abs(R).max(1)
    f2 = R.std(1)
    f3 = f1 / (f2 + 0.25)
    d1 = np.abs(np.diff(V, axis=1)).max(1)
    d2 = np.abs(np.diff(V, 2, axis=1)).max(1)
    cs = np.cumsum(V, axis=1)
    tot = cs[:, -1:]
    gstd = V.std(1) + 1e-9
    s = np.arange(8, d - 7)
    m1 = cs[:, s - 1] / s
    m2 = (tot - cs[:, s - 1]) / (d - s)
    f6 = np.abs(m1 - m2).max(1) / gstd

    def zc(cols):
        h = V[:, cols]
        m = h.mean(1, keepdims=True)
        return (h[:, 1:] * h[:, :-1] < 0).sum(1).astype(np.float64)  # raw crossings of 0

    zc1 = zc(slice(0, d // 2))
    zc2 = zc(slice(d // 2, d))
    f7 = np.abs(zc1 - zc2)

    def zcc(cols):
        h = V[:, cols]
        m = h.mean(1, keepdims=True)
        a = h[:, 1:] - m
        b = h[:, :-1] - m
        return (a * b < 0).sum(1).astype(np.float64)

    f7 = np.abs(zcc(slice(0, d // 2)) - zcc(slice(d // 2, d)))
    MM = np.empty_like(V)
    for j in range(d):
        lo, hi = max(0, j - 3), min(d, j + 4)
        MM[:, j] = np.median(V[:, lo:hi], axis=1)
    f8 = np.abs(V - MM).max(1) / gstd
    w = np.lib.stride_tricks.sliding_window_view(V, 8, axis=1)
    f9 = w.std(-1).max(1) / gstd
    f10 = (V.max(1) - V.min(1)) / gstd
    return np.stack([f1, f2, f3, d1, d2, f6, f7, f8, f9, f10], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    V = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    F = feats(V)
    n = len(y)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-12] = 1.0
    Z = (F - mu) / sd
    p = y.sum()
    sw = np.where(y > 0.5, n / (2.0 * max(p, 1.0)), n / (2.0 * max(n - p, 1.0)))
    W = np.zeros(Z.shape[1])
    b = 0.0
    mW = vW = mb = vb = 0.0
    for it in range(1, ITERS + 1):
        z = Z @ W + b
        pr = 1.0 / (1.0 + np.exp(-z))
        g = sw * (pr - y)
        gW = Z.T @ g / n + L2 * W
        gb = g.sum() / n
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** it)) / (np.sqrt(vW / (1 - 0.999 ** it)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** it)) / (np.sqrt(vb / (1 - 0.999 ** it)) + 1e-8)
    W2 = np.zeros((Z.shape[1], C)); W2[:, 1] = W
    b2 = np.zeros(C); b2[1] = b
    out = struct.pack("<4i", 0x46455831, Z.shape[1], C, d)
    out += mu.astype("<f4").tobytes() + (1.0 / sd).astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-statfeat: ./infer weights.bin in.rec N
 * Recomputes the same double-precision statistics as train.py per 64-byte record,
 * standardizes with stored mu/invsd, scores logistic, argmax (first max wins). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median_of(const double *v, int m) {
    double t[8];
    memcpy(t, v, sizeof(double) * (size_t)m);
    qsort(t, m, sizeof(double), cmpd);
    return m & 1 ? t[m / 2] : 0.5 * (t[m / 2 - 1] + t[m / 2]);
}

static int D;
static double TF, TP; /* precomputed in main: linear-fit constants */

static void features(const unsigned char *xb, double *f) {
    double v[64], R[64], MM[64];
    double mean = 0, mn = 1e300, mx = -1e300;
    for (int j = 0; j < D; j++) {
        v[j] = (double)xb[j] / 255.0 * 8.0 - 4.0;
        mean += v[j];
        if (v[j] < mn) mn = v[j];
        if (v[j] > mx) mx = v[j];
    }
    mean /= D;
    double num = 0;
    for (int j = 0; j < D; j++) num += (j - TP) * (v[j] - mean);
    double slope = num / TF;
    double ss = 0, ss2 = 0;
    for (int j = 0; j < D; j++) {
        R[j] = v[j] - mean - slope * (j - TP);
        ss += R[j] * R[j];
    }
    double rmean = ss / D;
    double rstd = sqrt(rmean);
    f[0] = 0; for (int j = 0; j < D; j++) if (fabs(R[j]) > f[0]) f[0] = fabs(R[j]);
    f[1] = rstd;
    f[2] = f[0] / (rstd + 0.25);
    double m1 = -1e300, m2 = -1e300;
    for (int j = 1; j < D; j++) { double a = fabs(v[j] - v[j - 1]); if (a > m1) m1 = a; }
    for (int j = 2; j < D; j++) { double a = fabs(v[j] - 2 * v[j - 1] + v[j - 2]); if (a > m2) m2 = a; }
    f[3] = m1; f[4] = m2;
    /* global std */
    double gv = 0;
    for (int j = 0; j < D; j++) { double q = v[j] - mean; gv += q * q; }
    double gstd = sqrt(gv / D) + 1e-9;
    /* best-split mean shift, s = 8..D-8 */
    double cs = 0, tot = 0;
    for (int j = 0; j < D; j++) tot += v[j];
    double best = 0;
    for (int s = 8; s <= D - 8; s++) {
        cs += v[s - 1];
        double a = cs / s, b = (tot - cs) / (D - s);
        if (fabs(a - b) > best) best = fabs(a - b);
    }
    f[5] = best / gstd;
    /* zero-crossing counts around half means */
    int zc[2] = {0, 0};
    for (int half = 0; half < 2; half++) {
        int lo = half * (D / 2), hi = lo + D / 2, hm = 0;
        for (int j = lo; j < hi; j++) hm += xb[j]; /* use v mean, not byte mean */
        hm = 0;
        double hv = 0;
        for (int j = lo; j < hi; j++) hv += v[j];
        hv /= (D / 2);
        for (int j = lo + 1; j < hi; j++)
            if ((v[j] - hv) * (v[j - 1] - hv) < 0) zc[half]++;
    }
    f[6] = fabs((double)zc[0] - zc[1]);
    /* moving median (window clipped to edges, width up to 7) */
    for (int j = 0; j < D; j++) {
        int lo = j - 3 < 0 ? 0 : j - 3;
        int hi = j + 4 > D ? D : j + 4;
        MM[j] = median_of(v + lo, hi - lo);
    }
    double m8 = 0;
    for (int j = 0; j < D; j++) { double a = fabs(v[j] - MM[j]) / gstd; if (a > m8) m8 = a; }
    f[7] = m8;
    /* max 8-window std / global std */
    double mw = 0;
    for (int s0 = 0; s0 + 8 <= D; s0++) {
        double s = 0, q = 0;
        for (int j = s0; j < s0 + 8; j++) { s += v[j]; q += v[j] * v[j]; }
        s /= 8; q /= 8;
        double sd = sqrt(q - s * s) / gstd;
        if (sd > mw) mw = sd;
    }
    f[8] = mw;
    f[9] = (mx - mn) / gstd;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46455831) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2]; D = hd[3];
    if (F < 1 || C < 1 || C > 256 || D < 8 ||
        nw != 16 + 4L * (2 * F + (long)F * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 4), *invsd = mu + F;
    const float *W = invsd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double tsum = 0, tsq = 0;
    for (int j = 0; j < D; j++) { tsum += j; tsq += (double)j * j; }
    TP = tsum / D;
    TF = tsq - D * TP * TP;
    double *f = malloc(sizeof(double) * F);
    double *sc = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++)
                s += (double)W[(long)j * C + c] * ((f[j] - (double)mu[j]) * (double)invsd[j]);
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        fputc(best, stdout);
    }
    return 0;
}
```