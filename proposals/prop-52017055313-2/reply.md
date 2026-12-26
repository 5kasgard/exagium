```hypothesis
Family: label-statfeat — handcrafted time-series anomaly statistics (level-shift splits, spike/derivative extrema, per-window and half-window Goertzel amplitudes, dominant-sinusoid residual energy) fed to a multinomial logistic head trained with class-balanced Adam.
Why: the card says anomalies are exactly spike (+8sd single sample), level shift (+6sd), or frequency change; features 6/9 catch spikes, 10/11 catch shifts, 21-29 catch frequency changes. 30 double features + linear head should beat a 64*256 lookup linear model that must learn these statistics from raw bytes, at ~100x lower infer cost.
Failure signature: if dev accuracy of statfeat does not exceed label-linear (or cost is not far lower), the features miss the injected anomaly modes.
Deterministic: pure-Python double feature extraction mirrored exactly in C; no RNG in training (zeros init, full-batch Adam).
```

```python
"""label-statfeat: handcrafted anomaly statistics + logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (30 doubles, identical arithmetic mirrored in infer.c): mean, sd, min, max,
range, mean|d1|, max|d1|, max|d2|, mean|d2|, max|v-median|, half-mean diff,
max split-mean diff (k=8..56 step 4), log sd-ratio of halves, 8 Goertzel amplitudes
(k=1..8, full window), 7 |half-amplitude diffs| (k=2..8), residual sd and max|residual|
after removing the dominant fitted sinusoid. Class-balanced softmax, Adam, no RNG.
Weights: int32 magic 0x31544153 ("SAT1"), D=64, F, C; float64 mu[F], sd[F], W[F*C], b[C]."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x31544153
D, F, C = 64, 30, 2
ITERS, LR, L2 = 3000, 0.1, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(rec):
    n = D
    v = [(rec[i] - 127.5) * 8.0 / 255.0 for i in range(n)]
    mean = 0.0
    for x in v:
        mean += x
    mean /= n
    var = 0.0
    for x in v:
        var += (x - mean) * (x - mean)
    var /= n
    sd = math.sqrt(var)
    vmin = vmax = v[0]
    for x in v:
        if x < vmin:
            vmin = x
        if x > vmax:
            vmax = x
    d1 = [v[i + 1] - v[i] for i in range(n - 1)]
    d2 = [d1[i + 1] - d1[i] for i in range(n - 2)]
    m1 = 0.0
    x1 = 0.0
    for x in d1:
        a = x if x >= 0 else -x
        m1 += a
        if a > x1:
            x1 = a
    m1 /= n - 1
    m2 = 0.0
    x2 = 0.0
    for x in d2:
        a = x if x >= 0 else -x
        m2 += a
        if a > x2:
            x2 = a
    m2 /= n - 2
    s = sorted(v)
    med = 0.5 * (s[n // 2 - 1] + s[n // 2])
    f9 = 0.0
    for x in v:
        a = x - med
        if a < 0:
            a = -a
        if a > f9:
            f9 = a
    h = n // 2
    ma = 0.0
    for i in range(h):
        ma += v[i]
    ma /= h
    mb = 0.0
    for i in range(h, n):
        mb += v[i]
    mb /= n - h
    f11 = 0.0
    for k in range(8, 57, 4):
        sa = 0.0
        for i in range(k):
            sa += v[i]
        sb = 0.0
        for i in range(k, n):
            sb += v[i]
        a = sa / k - sb / (n - k)
        if a < 0:
            a = -a
        if a > f11:
            f11 = a
    va = 0.0
    for i in range(h):
        va += (v[i] - ma) * (v[i] - ma)
    va /= h
    vb = 0.0
    for i in range(h, n):
        vb += (v[i] - mb) * (v[i] - mb)
    vb /= n - h
    f12 = math.log((math.sqrt(va) + 1e-6) / (math.sqrt(vb) + 1e-6))
    amps, css, sns = [], [], []
    for k in range(1, 9):
        cs = sn = 0.0
        for i in range(n):
            t = 2.0 * math.pi * k * i / n
            cs += v[i] * math.cos(t)
            sn += v[i] * math.sin(t)
        amps.append(2.0 / n * math.sqrt(cs * cs + sn * sn))
        css.append(cs)
        sns.append(sn)
    hd = []
    for k in range(2, 9):
        cs = sn = 0.0
        for i in range(h):
            t = 2.0 * math.pi * k * i / h
            cs += v[i] * math.cos(t)
            sn += v[i] * math.sin(t)
        a1 = 2.0 / h * math.sqrt(cs * cs + sn * sn)
        cs = sn = 0.0
        for i in range(h, n):
            t = 2.0 * math.pi * k * (i - h) / h
            cs += v[i] * math.cos(t)
            sn += v[i] * math.sin(t)
        a2 = 2.0 / h * math.sqrt(cs * cs + sn * sn)
        a = a1 - a2
        hd.append(a if a >= 0 else -a)
    kb = 0
    for k in range(1, 8):
        if amps[k] > amps[kb]:
            kb = k
    a = 2.0 / n * css[kb]
    b = 2.0 / n * sns[kb]
    k1 = kb + 1
    r2 = 0.0
    rmax = 0.0
    for i in range(n):
        t = 2.0 * math.pi * k1 * i / n
        r = v[i] - mean - a * math.cos(t) - b * math.sin(t)
        r2 += r * r
        ra = r if r >= 0 else -r
        if ra > rmax:
            rmax = ra
    rsd = math.sqrt(r2 / n)
    return [mean, sd, vmin, vmax, vmax - vmin, m1, x1, x2, m2, f9,
            ma - mb, f11, f12] + amps + hd + [rsd, rmax]


def main():
    card = json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = np.array([feats(r) for r in recs], dtype=np.float64)
    n = X.shape[0]
    mu = X.mean(axis=0)
    sdv = X.std(axis=0)
    sdv[sdv < 1e-12] = 1.0
    Z = (X - mu) / sdv
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    cnt = np.maximum(np.bincount(y, minlength=C), 1)
    w = (n / (2.0 * cnt))[y]
    W = np.zeros((F, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb_ = np.zeros_like(b); vb_ = np.zeros_like(b)
    for t in range(1, ITERS + 1):
        S = Z @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) * w[:, None] / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(axis=0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb_ = 0.9 * mb_ + 0.1 * gb; vb_ = 0.999 * vb_ + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb_ / (1 - 0.9 ** t)) / (np.sqrt(vb_ / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, D, F, C)
    out += mu.astype("<f8").tobytes() + sdv.astype("<f8").tobytes()
    out += W.astype("<f8").tobytes() + b.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-statfeat: ./infer weights.bin in.rec N
 * Mirrors train.py feature extraction exactly (double arithmetic, same order).
 * Weights: int32 magic 0x31544153, D, F, C; float64 mu[F], sd[F], W[F*C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define PI 3.14159265358979323846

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

static void features(const unsigned char *rec, double *f) {
    int n = D, h = n / 2, i, k;
    double v[D];
    for (i = 0; i < n; i++) v[i] = (rec[i] - 127.5) * 8.0 / 255.0;
    double mean = 0.0;
    for (i = 0; i < n; i++) mean += v[i];
    mean /= n;
    double var = 0.0;
    for (i = 0; i < n; i++) var += (v[i] - mean) * (v[i] - mean);
    var /= n;
    double sd = sqrt(var);
    double vmin = v[0], vmax = v[0];
    for (i = 0; i < n; i++) {
        if (v[i] < vmin) vmin = v[i];
        if (v[i] > vmax) vmax = v[i];
    }
    double d1[D], d2[D];
    for (i = 0; i < n - 1; i++) d1[i] = v[i + 1] - v[i];
    for (i = 0; i < n - 2; i++) d2[i] = d1[i + 1] - d1[i];
    double m1 = 0.0, x1 = 0.0;
    for (i = 0; i < n - 1; i++) {
        double a = d1[i] >= 0 ? d1[i] : -d1[i];
        m1 += a; if (a > x1) x1 = a;
    }
    m1 /= n - 1;
    double m2 = 0.0, x2 = 0.0;
    for (i = 0; i < n - 2; i++) {
        double a = d2[i] >= 0 ? d2[i] : -d2[i];
        m2 += a; if (a > x2) x2 = a;
    }
    m2 /= n - 2;
    double s[D];
    memcpy(s, v, sizeof s);
    qsort(s, n, sizeof(double), cmpd);
    double med = 0.5 * (s[n / 2 - 1] + s[n / 2]);
    double f9 = 0.0;
    for (i = 0; i < n; i++) {
        double a = v[i] - med; if (a < 0) a = -a;
        if (a > f9) f9 = a;
    }
    double ma = 0.0;
    for (i = 0; i < h; i++) ma += v[i];
    ma /= h;
    double mb = 0.0;
    for (i = h; i < n; i++) mb += v[i];
    mb /= n - h;
    double f11 = 0.0;
    for (k = 8; k <= 56; k += 4) {
        double sa = 0.0, sb = 0.0;
        for (i = 0; i < k; i++) sa += v[i];
        for (i = k; i < n; i++) sb += v[i];
        double a = sa / k - sb / (n - k);
        if (a < 0) a = -a;
        if (a > f11) f11 = a;
    }
    double va = 0.0, vb = 0.0;
    for (i = 0; i < h; i++) va += (v[i] - ma) * (v[i] - ma);
    va /= h;
    for (i = h; i < n; i++) vb += (v[i] - mb) * (v[i] - mb);
    vb /= n - h;
    double f12 = log((sqrt(va) + 1e-6) / (sqrt(vb) + 1e-6));
    double amps[8], css[8], sns[8];
    for (k = 1; k <= 8; k++) {
        double cs = 0.0, sn = 0.0;
        for (i = 0; i < n; i++) {
            double t = 2.0 * PI * k * i / n;
            cs += v[i] * cos(t); sn += v[i] * sin(t);
        }
        css[k - 1] = cs; sns[k - 1] = sn;
        amps[k - 1] = 2.0 / n * sqrt(cs * cs + sn * sn);
    }
    double hd[7];
    for (k = 2; k <= 8; k++) {
        double cs = 0.0, sn = 0.0;
        for (i = 0; i < h; i++) {
            double t = 2.0 * PI * k * i / h;
            cs += v[i] * cos(t); sn += v[i] * sin(t);
        }
        double a1 = 2.0 / h * sqrt(cs * cs + sn * sn);
        cs = 0.0; sn = 0.0;
        for (i = h; i < n; i++) {
            double t = 2.0 * PI * k * (i - h) / h;
            cs += v[i] * cos(t); sn += v[i] * sin(t);
        }
        double a2 = 2.0 / h * sqrt(cs * cs + sn * sn);
        double a = a1 - a2;
        hd[k - 2] = a >= 0 ? a : -a;
    }
    int kb = 0;
    for (k = 1; k < 8; k++) if (amps[k] > amps[kb]) kb = k;
    double a = 2.0 / n * css[kb], b = 2.0 / n * sns[kb];
    int k1 = kb + 1;
    double r2 = 0.0, rmax = 0.0;
    for (i = 0; i < n; i++) {
        double t = 2.0 * PI * k1 * i / n;
        double r = v[i] - mean - a * cos(t) - b * sin(t);
        r2 += r * r;
        double ra = r >= 0 ? r : -r;
        if (ra > rmax) rmax = ra;
    }
    f[0] = mean; f[1] = sd; f[2] = vmin; f[3] = vmax; f[4] = vmax - vmin;
    f[5] = m1; f[6] = x1; f[7] = x2; f[8] = m2; f[9] = f9;
    f[10] = ma - mb; f[11] = f11; f[12] = f12;
    for (k = 0; k < 8; k++) f[13 + k] = amps[k];
    for (k = 0; k < 7; k++) f[21 + k] = hd[k];
    f[28] = sqrt(r2 / n); f[29] = rmax;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, Dw, F, C;
    memcpy(&magic, wb, 4); memcpy(&Dw, wb + 4, 4);
    memcpy(&F, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != 0x31544153 || Dw != D || F != 30 || C != 2 ||
        nw != 16 + 8L * (2 * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 16), *sdv = mu + F;
    const double *W = sdv + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[30], sc[2];
    unsigned char out[1], hdr[4] = {1, 0, 0, 0};
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++)
                s += ((f[j] - mu[j]) / sdv[j]) * W[(long)j * C + c];
            sc[c] = s;
        }
        out[0] = sc[1] > sc[0] ? 1 : 0;
        fwrite(hdr, 1, 4, stdout);
        fwrite(out, 1, 1, stdout);
    }
    return 0;
}
```