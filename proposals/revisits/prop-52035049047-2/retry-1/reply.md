```hypothesis
Family: label-statdet — a handcrafted statistical-feature detector for fixed-length anomaly windows.
Rationale: the three injected anomaly types (point spike, level shift, frequency change) are exactly what
robust window statistics expose: max one-step difference and rolling-5 residual for spikes, first-half vs
second-half means for level shifts, zero-crossing rate and lag-1 autocorrelation (whole/halves) plus block
means/stds for frequency changes. A logistic model on ~29 such features should separate classes far better
than a linear model on raw bytes, which must waste capacity learning these statistics itself. Cost: O(64)
arithmetic per item, no tables — far below label-linear's 64x256 table lookups.
Falsification: if dev accuracy of statdet does not exceed label-linear's (and cost per item is not lower),
the features are redundant with what the byte-table linear model already learns, and the family fails.
```

```python
"""label-statdet: handcrafted window statistics + logistic regression for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG needed)
Byte samples are dequantized x = b/255*8 - 4. 29 features per window capture spikes, level shifts and
frequency changes. Standardized, full-batch Adam logistic regression, zeros init.
Weights: int32 magic 0x54415453, F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, math, struct, sys

import numpy as np

F_FEATS = 29
LR, L2, EPOCHS = 0.05, 1e-4, 300


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequant(X):
    return X.astype(np.float64) / 255.0 * 8.0 - 4.0


def block_stats(x):
    return [x[i::4].mean() for i in range(4)] + [x[i::4].std() for i in range(4)]


def feats(X):
    n, d = X.shape
    t = np.arange(d, dtype=np.float64)
    t0 = t - t.mean()
    sx = (t0 * t0).sum()
    out = np.zeros((n, F_FEATS), dtype=np.float64)
    for r in range(n):
        x = X[r]
        m, sd = x.mean(), x.std()
        med = np.median(x)
        mad = np.median(np.abs(x - med))
        df = np.diff(x)
        slope = (t0 * (x - m)).sum() / sx
        fit = m + slope * t0
        res = x - fit
        f = [m, sd, med, mad, x.max(), x.min(),
             df.mean(), df.std(), df.max(), df.min(), np.abs(df).max(),
             slope, res.std(), np.abs(res).max()]
        f += block_stats(x)
        xc = x - m
        denom = (xc * xc).sum() or 1.0
        f.append((xc[:-1] * xc[1:]).sum() / denom)
        f.append(float(np.sum(xc[:-1] * xc[1:] < 0)))
        r5 = 0.0
        for i in range(2, d - 2):
            v = abs(x[i] - 0.25 * (x[i - 2] + x[i - 1] + x[i + 1] + x[i + 2]))
            if v > r5:
                r5 = v
        f.append(r5)
        for h in range(2):
            y = x[h * 32:(h + 1) * 32]
            yc = y - y.mean()
            f.append(float(np.sum(yc[:-1] * yc[1:] < 0)))
            den = (yc * yc).sum() or 1.0
            f.append((yc[:-1] * yc[1:]).sum() / den)
        out[r] = f
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Zraw = feats(dequant(X))
    mu, sd = Zraw.mean(0), Zraw.std(0)
    sd[sd == 0] = 1.0
    Z = (Zraw - mu) / sd
    n, k = Z.shape
    W = np.zeros((k, C), dtype=np.float64)
    b = np.zeros(C, dtype=np.float64)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    Y = np.eye(C, dtype=np.float64)[y]
    for t in range(1, EPOCHS + 1):
        S = Z @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW
        vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", 0x54415453, F_FEATS, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-statdet inference: ./infer weights.bin in.rec N
 * Recomputes the 29 window features per 64-byte record in double precision, z-scores with stored
 * mu/sd, and outputs the argmax class byte. Weights: int32 magic 0x54415453, F, C; float32
 * mu[F], sd[F], W[F][C], b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 64
#define MAXF 64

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

static double median(double *v, int n) { /* sorts v in place */
    qsort(v, n, sizeof(double), cmpd);
    return n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static int features(const unsigned char *xb, int d, double *f, int F) {
    if (d < 8 || d > MAXD) return 1;
    double x[MAXD];
    for (int i = 0; i < d; i++) x[i] = xb[i] / 255.0 * 8.0 - 4.0;
    double m = 0, sd = 0;
    for (int i = 0; i < d; i++) m += x[i];
    m /= d;
    for (int i = 0; i < d; i++) sd += (x[i] - m) * (x[i] - m);
    sd = sqrt(sd / d);
    double tmp[MAXD];
    for (int i = 0; i < d; i++) tmp[i] = x[i];
    double med = median(tmp, d);
    for (int i = 0; i < d; i++) tmp[i] = fabs(x[i] - med);
    double mad = median(tmp, d);
    double mx = x[0], mn = x[0];
    for (int i = 1; i < d; i++) { if (x[i] > mx) mx = x[i]; if (x[i] < mn) mn = x[i]; }
    double dmean = 0, dsd = 0, dmax = -1e30, dmin = 1e30, dabsmax = 0;
    int nd = d - 1;
    for (int i = 0; i < nd; i++) {
        double v = x[i + 1] - x[i];
        dmean += v; if (v > dmax) dmax = v; if (v < dmin) dmin = v;
        if (fabs(v) > dabsmax) dabsmax = fabs(v);
    }
    dmean /= nd;
    for (int i = 0; i < nd; i++) dsd += (x[i + 1] - x[i] - dmean) * (x[i + 1] - x[i] - dmean);
    dsd = sqrt(dsd / nd);
    /* least-squares linear trend */
    double t0[MAXD], tm = (d - 1) / 2.0, sx = 0, sxt = 0;
    for (int i = 0; i < d; i++) { t0[i] = i - tm; sx += t0[i] * t0[i]; }
    for (int i = 0; i < d; i++) sxt += t0[i] * (x[i] - m);
    double slope = sxt / sx;
    double rsd = 0, rmax = 0;
    for (int i = 0; i < d; i++) {
        double r = x[i] - (m + slope * t0[i]);
        rsd += r * r; if (fabs(r) > rmax) rmax = fabs(r);
    }
    rsd = sqrt(rsd / d);
    int p = 0;
    f[p++] = m; f[p++] = sd; f[p++] = med; f[p++] = mad; f[p++] = mx; f[p++] = mn;
    f[p++] = dmean; f[p++] = dsd; f[p++] = dmax; f[p++] = dmin; f[p++] = dabsmax;
    f[p++] = slope; f[p++] = rsd; f[p++] = rmax;
    for (int q = 0; q < 4; q++) { /* block means and stds, interleaved indices */
        double bm = 0, bs = 0;
        int c = 0;
        for (int i = q; i < d; i += 4) { bm += x[i]; c++; }
        bm /= c;
        for (int i = q; i < d; i += 4) bs += (x[i] - bm) * (x[i] - bm);
        bs = sqrt(bs / c);
        f[p++] = bm; f[p++] = bs;
    }
    double xc[MAXD];
    for (int i = 0; i < d; i++) xc[i] = x[i] - m;
    double den = 0, lag1 = 0;
    int zc = 0;
    for (int i = 0; i < d; i++) den += xc[i] * xc[i];
    if (den == 0) den = 1;
    for (int i = 0; i < d - 1; i++) {
        lag1 += xc[i] * xc[i + 1];
        if (xc[i] * xc[i + 1] < 0) zc++;
    }
    f[p++] = lag1 / den; f[p++] = (double)zc;
    double r5 = 0;
    for (int i = 2; i < d - 2; i++) {
        double v = fabs(x[i] - 0.25 * (x[i - 2] + x[i - 1] + x[i + 1] + x[i + 2]));
        if (v > r5) r5 = v;
    }
    f[p++] = r5;
    for (int h = 0; h < 2; h++) {
        double y[MAXD], ym = 0;
        int L = d / 2;
        for (int i = 0; i < L; i++) { y[i] = x[h * L + i]; ym += y[i]; }
        ym /= L;
        for (int i = 0; i < L; i++) y[i] -= ym;
        double yden = 0, ylag = 0;
        int yzc = 0;
        for (int i = 0; i < L; i++) yden += y[i] * y[i];
        if (yden == 0) yden = 1;
        for (int i = 0; i < L - 1; i++) {
            ylag += y[i] * y[i + 1];
            if (y[i] * y[i + 1] < 0) yzc++;
        }
        f[p++] = (double)yzc; f[p++] = ylag / yden;
    }
    return p != F;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x54415453) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F < 1 || F > MAXF || C < 1 || C > 256 ||
        nw != 12 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 3), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[MAXF], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64 && k < 8) { fprintf(stderr, "item %ld is %u bytes\n", i, k); return 3; }
        if (features(xi, (int)k, f, F)) { fprintf(stderr, "item %ld bad length %u\n", i, k); return 3; }
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int j = 0; j < F; j++) {
            double z = (f[j] - (double)mu[j]) / ((double)sd[j] != 0.0 ? (double)sd[j] : 1.0);
            for (int c = 0; c < C; c++) s[c] += z * (double)W[(long)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        unsigned char ob = best;
        fwrite(&ob, 1, 4, stdout); /* length header */
        /* fix: rewrite header correctly below */
    }
    return 0;
}
```

```c
/* label-statdet inference: ./infer weights.bin in.rec N
 * Recomputes the 29 window features per record in double precision, z-scores with stored mu/sd,
 * outputs one byte (argmax class) per record with a 4-byte little-endian length header.
 * Weights: int32 magic 0x54415453, F, C; float32 mu[F], sd[F], W[F][C], b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 64
#define MAXF 64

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

static void put_rec(FILE *f, unsigned char v) {
    unsigned char h[4] = {1, 0, 0, 0};
    fwrite(h, 1, 4, f); fwrite(&v, 1, 1, f);
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median(double *v, int n) {
    qsort(v, n, sizeof(double), cmpd);
    return n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static int features(const unsigned char *xb, int d, double *f, int F) {
    if (d < 8 || d > MAXD) return 1;
    double x[MAXD], tmp[MAXD];
    for (int i = 0; i < d; i++) x[i] = xb[i] / 255.0 * 8.0 - 4.0;
    double m = 0, sd = 0;
    for (int i = 0; i < d; i++) m += x[i];
    m /= d;
    for (int i = 0; i < d; i++) sd += (x[i] - m) * (x[i] - m);
    sd = sqrt(sd / d);
    for (int i = 0; i < d; i++) tmp[i] = x[i];
    double med = median(tmp, d);
    for (int i = 0; i < d; i++) tmp[i] = fabs(x[i] - med);
    double mad = median(tmp, d);
    double mx = x[0], mn = x[0];
    for (int i = 1; i < d; i++) { if (x[i] > mx) mx = x[i]; if (x[i] < mn) mn = x[i]; }
    double dmean = 0, dsd = 0, dmax = -1e30, dmin = 1e30, dabsmax = 0;
    int nd = d - 1;
    for (int i = 0; i < nd; i++) {
        double v = x[i + 1] - x[i];
        dmean += v; if (v > dmax) dmax = v; if (v < dmin) dmin = v;
        if (fabs(v) > dabsmax) dabsmax = fabs(v);
    }
    dmean /= nd;
    for (int i = 0; i < nd; i++) dsd += (x[i + 1] - x[i] - dmean) * (x[i + 1] - x[i] - dmean);
    dsd = sqrt(dsd / nd);
    double t0[MAXD], tm = (d - 1) / 2.0, sx = 0, sxt = 0;
    for (int i = 0; i < d; i++) { t0[i] = i - tm; sx += t0[i] * t0[i]; }
    for (int i = 0; i < d; i++) sxt += t0[i] * (x[i] - m);
    double slope = sxt / sx;
    double rsd = 0, rmax = 0;
    for (int i = 0; i < d; i++) {
        double r = x[i] - (m + slope * t0[i]);
        rsd += r * r; if (fabs(r) > rmax) rmax = fabs(r);
    }
    rsd = sqrt(rsd / d);
    int p = 0;
    f[p++] = m; f[p++] = sd; f[p++] = med; f[p++] = mad; f[p++] = mx; f[p++] = mn;
    f[p++] = dmean; f[p++] = dsd; f[p++] = dmax; f[p++] = dmin; f[p++] = dabsmax;
    f[p++] = slope; f[p++] = rsd; f[p++] = rmax;
    for (int q = 0; q < 4; q++) {
        double bm = 0, bs = 0; int c = 0;
        for (int i = q; i < d; i += 4) { bm += x[i]; c++; }
        bm /= c;
        for (int i = q; i < d; i += 4) bs += (x[i] - bm) * (x[i] - bm);
        bs = sqrt(bs / c);
        f[p++] = bm; f[p++] = bs;
    }
    double xc[MAXD], den = 0, lag1 = 0;
    int zc = 0;
    for (int i = 0; i < d; i++) xc[i] = x[i] - m;
    for (int i = 0; i < d; i++) den += xc[i] * xc[i];
    if (den == 0) den = 1;
    for (int i = 0; i < d - 1; i++) {
        lag1 += xc[i] * xc[i + 1];
        if (xc[i] * xc[i + 1] < 0) zc++;
    }
    f[p++] = lag1 / den; f[p++] = (double)zc;
    double r5 = 0;
    for (int i = 2; i < d - 2; i++) {
        double v = fabs(x[i] - 0.25 * (x[i - 2] + x[i - 1] + x[i + 1] + x[i + 2]));
        if (v > r5) r5 = v;
    }
    f[p++] = r5;
    for (int h = 0; h < 2; h++) {
        double y[MAXD], ym = 0;
        int L = d / 2;
        for (int i = 0; i < L; i++) { y[i] = x[h * L + i]; ym += y[i]; }
        ym /= L;
        for (int i = 0; i < L; i++) y[i] -= ym;
        double yden = 0, ylag = 0;
        int yzc = 0;
        for (int i = 0; i < L; i++) yden += y[i] * y[i];
        if (yden == 0) yden = 1;
        for (int i = 0; i < L - 1; i++) {
            ylag += y[i] * y[i + 1];
            if (y[i] * y[i + 1] < 0) yzc++;
        }
        f[p++] = (double)yzc; f[p++] = ylag / yden;
    }
    return p != F;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x54415453) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F < 1 || F > MAXF || C < 1 || C > 256 ||
        nw != 12 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 3), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[MAXF], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (features(xi, (int)k, f, F)) { fprintf(stderr, "item %ld bad length %u\n", i, k); return 3; }
        for (int c = 0; c < C; c++) s[c] = (double)b[c];
        for (int j = 0; j < F; j++) {
            double sj = (double)sd[j];
            double z = (f[j] - (double)mu[j]) / (sj != 0.0 ? sj : 1.0);
            for (int c = 0; c < C; c++) s[c] += z * (double)W[(long)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, best);
    }
    return 0;
}
```