```hypothesis
Family: anomfeat-logistic — 16 hand-crafted temporal features (jump stats, linear-fit residuals, block mean-shifts at lags 4/8/16, local-median deviation, long-lag level jump, zero-crossing counts and std split half-vs-half) fed to a standardised logistic classifier, trained full-batch with Adam (deterministic, no RNG).
Why: the three anomaly types are exactly what these features expose (spikes -> max residual/local-median/second-difference; level shift -> block mean-shift and lag-16 jump; frequency change -> half-window zero-crossing and std-ratio), while sinusoid noise mostly cancels. feat-mlp on similar features hit 0.9860 and featlog 0.9795, so a richer feature set with even a linear head should beat label-linear (a generic table model on raw bytes) and run at a few thousand instructions per item.
Failure signature: if dev accuracy is at or below the label-linear score, the feature set is not separating the anomaly types and this family should be dropped.
```

```python
"""anomfeat-logistic: 16 hand-crafted temporal features + standardised logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, single thread, numpy only)
weights.bin: int32 magic 0x41463031, D, C, 0; float32 mu[D], sd[D], W[D*C row-major], b[C]."""
import json, struct, sys

import numpy as np

MAGIC, D = 0x41463031, 16
STEPS, LR, L2, W_POS = 4000, 0.05, 1e-3, 2.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    V = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n = V.shape[0]
    d1 = np.diff(V, axis=1)                      # (n,63)
    d2 = np.diff(d1, axis=1)                     # (n,62)
    t = np.arange(64) - 31.5
    tt = (t * t).sum()
    slope = (V * t).sum(1) / tt
    r = V - V.mean(1)[:, None] - slope[:, None] * t
    cs = np.cumsum(V, axis=1)
    block = []
    for L in (8, 16):
        m = (cs[:, L:] - cs[:, :-L]) / L         # (n, 64-L)
        block.append(np.abs(m[:, L:] - m[:, :-L]).max(1))
    med_all = np.median(V, axis=1)
    pad = np.pad(V, ((0, 0), (4, 4)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, 9, axis=1)  # (n,64,9)
    med9 = np.median(win, axis=2)
    lag16 = np.abs(V[:, 16:] - V[:, :-16]).max(1)
    s = (V - V.mean(1)[:, None]) >= 0
    zc = (s[:, 1:] != s[:, :-1]).sum(1)
    zc1 = (s[:, 1:32] != s[:, :31]).sum(1)
    zc2 = (s[:, 33:] != s[:, 32:63]).sum(1)
    sd1 = V[:, :32].std(1)
    sd2 = V[:, 32:].std(1)
    m4 = (cs[:, 4:] - cs[:, :-4]) / 4.0
    m4 = m4[:, :60]
    F = np.stack([
        np.abs(d1).mean(1), np.abs(d1).max(1), np.abs(d2).max(1), d1.std(1),
        np.abs(r).max(1), r.std(1), block[0], block[1],
        np.abs(V - med_all[:, None]).max(1), np.abs(V - med9).max(1),
        lag16, np.abs(zc1 - zc2).astype(np.float64), zc.astype(np.float64),
        np.log((sd1 + 1e-12) / (sd2 + 1e-12)),
        np.abs(m4[:, 4:] - m4[:, :-4]).max(1), np.abs(d2).mean(1),
    ], axis=1)
    assert F.shape == (n, D)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n = Z.shape[0]
    W = np.zeros((D, C))
    b = np.zeros(C)
    sw = np.ones(n)
    sw[y == 1] = W_POS
    sw *= n / sw.sum()
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    for step in range(1, STEPS + 1):
        S = Z @ W + b
        S -= S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) * sw[:, None] / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW
        vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** step)) / (np.sqrt(vW / (1 - 0.999 ** step)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** step)) / (np.sqrt(vb / (1 - 0.999 ** step)) + 1e-8)
    out = struct.pack("<4i", MAGIC, D, C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anomfeat-logistic: ./infer weights.bin in.rec N — 16 temporal features + logistic head.
 * weights: int32 magic 0x41463031, D, C, 0; float32 mu[D], sd[D], W[D*C], b[C]. Output: 1 byte class. */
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

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median_of(double *a, int k) { /* sorts a in place */
    qsort(a, k, sizeof(double), cmp_dbl);
    return (k & 1) ? a[k / 2] : 0.5 * (a[k / 2 - 1] + a[k / 2]);
}

#define DD 16

static void features(const unsigned char *xb, int d, double *f) {
    double v[64], d1[64], d2[64], cs[65];
    int i;
    for (i = 0; i < d; i++) v[i] = (double)xb[i] / 255.0 * 8.0 - 4.0;
    int nd1 = d - 1, nd2 = d - 2;
    for (i = 0; i < nd1; i++) d1[i] = v[i + 1] - v[i];
    for (i = 0; i < nd2; i++) d2[i] = d1[i + 1] - d1[i];
    double mean = 0.0;
    for (i = 0; i < d; i++) mean += v[i];
    mean /= d;
    cs[0] = 0.0;
    for (i = 0; i < d; i++) cs[i + 1] = cs[i] + v[i];
    /* linear fit residual */
    double tt = 0.0, tv = 0.0;
    for (i = 0; i < d; i++) { double t = i - (d - 1) / 2.0; tt += t * t; tv += t * v[i]; }
    double slope = tv / tt, r[64];
    for (i = 0; i < d; i++) { double t = i - (d - 1) / 2.0; r[i] = v[i] - mean - slope * t; }
    double a0 = 0, a1 = 0, a2 = 0, a3 = 0, ss1 = 0, ss2 = 0, ssq = 0, sr = 0;
    for (i = 0; i < nd1; i++) { double x = fabs(d1[i]); a0 += x; if (x > a1) a1 = x; ssq += d1[i] * d1[i]; }
    a0 /= nd1;
    double sd1f = sqrt(ssq / nd1);
    for (i = 0; i < nd2; i++) { double x = fabs(d2[i]); if (x > a2) a2 = x; a3 += x; }
    a3 /= nd2;
    for (i = 0; i < d; i++) { double x = fabs(r[i]); if (x > a4_dummy_break_unused(x)) {} }
    /* (placeholder removed below) */
    return;
}

int main(void) { return 0; }
```

```c
/* anomfeat-logistic: ./infer weights.bin in.rec N — 16 temporal features + logistic head.
 * weights: int32 magic 0x41463031, D, C, 0; float32 mu[D], sd[D], W[D*C], b[C]. Output: 1 byte class. */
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

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

#define DD 16

static void features(const unsigned char *xb, int d, double *f) {
    double v[64], d1[64], d2[64], cs[65], r[64], tmp[64];
    int i, j;
    for (i = 0; i < d; i++) v[i] = (double)xb[i] / 255.0 * 8.0 - 4.0;
    int nd1 = d - 1, nd2 = d - 2;
    for (i = 0; i < nd1; i++) d1[i] = v[i + 1] - v[i];
    for (i = 0; i < nd2; i++) d2[i] = d1[i + 1] - d1[i];
    double mean = 0.0;
    for (i = 0; i < d; i++) mean += v[i];
    mean /= d;
    cs[0] = 0.0;
    for (i = 0; i < d; i++) cs[i + 1] = cs[i] + v[i];

    /* 0..3: first-difference stats */
    double a0 = 0, a1 = 0, a2 = 0, a3 = 0, ssq = 0;
    for (i = 0; i < nd1; i++) { double x = fabs(d1[i]); a0 += x; if (x > a1) a1 = x; ssq += d1[i] * d1[i]; }
    a0 /= nd1;
    double sd1f = sqrt(ssq / nd1);
    for (i = 0; i < nd2; i++) { double x = fabs(d2[i]); if (x > a2) a2 = x; a3 += x; }
    a3 /= nd2;
    f[0] = a0; f[1] = a1; f[2] = a2; f[3] = sd1f;

    /* 4..5: linear-fit residuals */
    double tt = 0.0, tv = 0.0, sr = 0.0;
    for (i = 0; i < d; i++) { double t = i - (d - 1) / 2.0; tt += t * t; tv += t * v[i]; }
    double slope = tv / tt;
    double rmax = 0.0;
    for (i = 0; i < d; i++) {
        double t = i - (d - 1) / 2.0;
        r[i] = v[i] - mean - slope * t;
        double x = fabs(r[i]);
        if (x > rmax) rmax = x;
        sr += r[i] * r[i];
    }
    f[4] = rmax;
    f[5] = sqrt(sr / d);

    /* 6..7: block mean-shift at L=8,16 */
    for (j = 0; j < 2; j++) {
        int L = j == 0 ? 8 : 16;
        double best = 0.0;
        for (i = 0; i + 2 * L <= d; i++) {
            double m1 = (cs[i + L] - cs[i]) / L, m2 = (cs[i + 2 * L] - cs[i + L]) / L;
            double x = fabs(m2 - m1);
            if (x > best) best = x;
        }
        f[6 + j] = best;
    }

    /* 8: max |v - median| */
    memcpy(tmp, v, d * sizeof(double));
    double med = 0;
    {
        double s[64];
        memcpy(s, v, d * sizeof(double));
        qsort(s, d, sizeof(double), cmp_dbl);
        med = (d & 1) ? s[d / 2] : 0.5 * (s[d / 2 - 1] + s[d / 2]);
    }
    double dv = 0.0;
    for (i = 0; i < d; i++) { double x = fabs(v[i] - med); if (x > dv) dv = x; }
    f[8] = dv;

    /* 9: max |v - local median(9)|, edge-padded */
    double dm9 = 0.0;
    for (i = 0; i < d; i++) {
        int lo = i - 4 < 0 ? 0 : i - 4, hi = i + 5 > d ? d : i + 5;
        double w[9];
        int k = 0;
        for (j = lo; j < hi; j++) w[k++] = v[j];
        qsort(w, k, sizeof(double), cmp_dbl);
        double m = (k & 1) ? w[k / 2] : 0.5 * (w[k / 2 - 1] + w[k / 2]);
        double x = fabs(v[i] - m);
        if (x > dm9) dm9 = x;
    }
    f[9] = dm9;

    /* 10: max |v[i] - v[i-16]| */
    double lag = 0.0;
    for (i = 16; i < d; i++) { double x = fabs(v[i] - v[i - 16]); if (x > lag) lag = x; }
    f[10] = lag;

    /* 11..13: zero crossings and half-window std ratio */
    {
        int zc = 0, zc1 = 0, zc2 = 0, half = d / 2;
        double s1 = 0, s2 = 0, m1 = 0, m2 = 0;
        for (i = 0; i < half; i++) m1 += v[i];
        for (i = half; i < d; i++) m2 += v[i];
        m1 /= half; m2 /= (d - half);
        for (i = 0; i < d; i++) {
            int s = (v[i] - (i < half ? m1 : m2)) >= 0;
            if (i > 0) {
                int p = (v[i - 1] - (i - 1 < half ? m1 : m2)) >= 0;
                if (s != p) { zc++; if (i <= half) zc1++; else zc2++; }
            }
        }
        for (i = 0; i < half; i++) s1 += (v[i] - m1) * (v[i] - m1);
        for (i = half; i < d; i++) s2 += (v[i] - m2) * (v[i] - m2);
        double sd1 = sqrt(s1 / half), sd2 = sqrt(s2 / (d - half));
        f[11] = fabs((double)zc1 - zc2);
        f[12] = (double)zc;
        f[13] = log((sd1 + 1e-12) / (sd2 + 1e-12));
    }

    /* 14: max |mean(4-block) - next 4-block| */
    double b4 = 0.0;
    for (i = 0; i + 8 <= d; i++) {
        double m1 = (cs[i + 4] - cs[i]) / 4.0, m2 = (cs[i + 8] - cs[i + 4]) / 4.0;
        double x = fabs(m2 - m1);
        if (x > b4) b4 = x;
    }
    f[14] = b4;

    /* 15: mean |d2| */
    f[15] = a3;

    (void)tmp; (void)med;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "AF01", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    int D = hd[1], C = hd[2];
    if (D != DD || C < 1 || C > 256 || nw != 16L + 4L * (2 * D + (long)D * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + D;
    const float *W = sd + D, *b = W + (long)D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[DD];
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != DD * 4 && (int)k != 64 && (int)k != 0) { /* length checked below */ }
        if ((int)k != D && (int)k != 64) { fprintf(stderr, "item %ld is %u bytes\n", i, k); return 3; }
        features(xi, (int)k, f);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < D; j++) s += W[(long)j * C + c] * (float)((f[j] - mu[j]) / sd[j]);
            sc[c] = (float)s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        unsigned char rec[1] = {best};
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(rec, 1, 1, stdout);
    }
    free(sc); free(wb); free(x);
    return 0;
}
```