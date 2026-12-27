```hypothesis
Family: label-featlog — logistic regression on 18 hand-crafted time-series features computed per 64-sample window
(mean, std, min/max, robust max deviation from median scaled by MAD, max |diff|, first/second-half means and sds,
half-mean gap, zero crossings and lag-1 autocorrelation per half plus their gaps, max deviation from a rolling
median-of-5, kurtosis).
Why it should win: the anomalies are precisely spike (one huge point deviation), level shift (half-mean gap),
and frequency change (autocorrelation / zero-crossing / rolling-median changes). Raw byte tables (label-linear)
must learn these from 64 per-byte weights; a feature logistic sees each anomaly type through an almost-linearly
separable statistic, so it should beat the linear table on dev accuracy while costing ~18 simple passes over 64
bytes per item (comparable or cheaper than the 64x2 table lookup plus no hidden layer).
Falsification: if dev accuracy of the feature logistic is below label-linear's (or not better at lower ns/item),
the engineered statistics are not capturing the injected anomaly types and the family should be dropped.
```

```python
"""label-featlog: logistic regression on hand-crafted time-series features for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (float64, computed identically in infer.c): 0 mean, 1 std, 2 min, 3 max, 4 max|x-median|/(1.4826*MAD),
5 max|diff|, 6 mean first half, 7 mean second half, 8 |m2-m1|, 9 sd first half, 10 sd second half,
11 zero crossings first half, 12 zero crossings second half, 13 lag-1 autocorr first half, 14 lag-1 autocorr
second half, 15 |ac1-ac2|, 16 max|x - rolling median of 5|/(1.4826*MAD), 17 kurtosis. Rolling median windows
are centered, edges padded with nearest interior window median. Weights format: int32 magic 0x46455431, F, C, 0;
float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SEED, LR, L2, BATCH, EPOCHS = 1, 0.02, 1e-4, 64, 500


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64)
    n = x.shape[1]
    med = np.median(x, axis=1)
    mad = np.median(np.abs(x - med[:, None]), axis=1)
    rsd = 1.4826 * mad + 1e-6
    h = n // 2
    h1, h2 = x[:, :h], x[:, h:]

    def zc(part):
        c = part - part.mean(1, keepdims=True)
        return (c[:, :-1] * c[:, 1:] < 0).sum(1).astype(np.float64)

    def ac1(part):
        c = part - part.mean(1, keepdims=True)
        return (c[:, :-1] * c[:, 1:]).sum(1) / (part.shape[1] * part.var(1) + 1e-9)

    roll = np.median(sliding_window_view(x, 5, axis=1), axis=2)  # centers 2..n-3
    roll = np.pad(roll, ((0, 0), (2, 2)), mode="edge")
    m1, m2 = h1.mean(1), h2.mean(1)
    a1, a2 = ac1(h1), ac1(h2)
    kurt = ((x - x.mean(1, keepdims=True)) ** 4).mean(1) / (x.var(1) ** 2 + 1e-9)
    return np.stack([
        x.mean(1), x.std(1), x.min(1), x.max(1),
        np.abs(x - med[:, None]).max(1) / rsd,
        np.abs(np.diff(x, axis=1)).max(1),
        m1, m2, np.abs(m2 - m1), h1.std(1), h2.std(1),
        zc(h1), zc(h2), a1, a2, np.abs(a1 - a2),
        np.abs(x - roll).max(1) / rsd, kurt,
    ], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Fv = features(X)
    mu, sd = Fv.mean(0), Fv.std(0)
    sd[sd == 0] = 1.0
    Z = ((Fv - mu) / sd).astype(np.float32)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W, b = np.zeros((k, C), np.float32), np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x46455431, k, C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog: logistic on hand-crafted features. ./infer weights.bin in.rec N
 * Input records: d bytes. Output record: one byte, argmax class (first max wins).
 * Weights: int32 magic 0x46455431, F, C, 0; float32 mu[F], sd[F], W[F*C], b[C]. */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}
static double median(double *a, int n) {
    qsort(a, n, sizeof(double), cmpd);
    return (n & 1) ? a[n / 2] : (a[n / 2 - 1] + a[n / 2]) / 2.0;
}

#define MAXD 4096
static void features(const unsigned char *xb, int n, double *ft) {
    double x[MAXD];
    for (int i = 0; i < n; i++) x[i] = (double)xb[i];
    double xs[MAXD]; memcpy(xs, x, sizeof(double) * n);
    double med = median(xs, n);
    double ad[MAXD];
    for (int i = 0; i < n; i++) ad[i] = fabs(x[i] - med);
    double mad = median(ad, n);
    double rsd = 1.4826 * mad + 1e-6;
    double mxdev = 0, mx = x[0], mn = x[0], sum = 0;
    for (int i = 0; i < n; i++) {
        double a = fabs(x[i] - med);
        if (a > mxdev) mxdev = a;
        if (x[i] > mx) mx = x[i];
        if (x[i] < mn) mn = x[i];
        sum += x[i];
    }
    double mean = sum / n, var = 0, m4 = 0;
    for (int i = 0; i < n; i++) { double d = x[i] - mean; var += d * d; m4 += d * d * d * d; }
    var /= n; m4 /= n;
    double mxdif = 0;
    for (int i = 0; i < n - 1; i++) { double a = fabs(x[i + 1] - x[i]); if (a > mxdif) mxdif = a; }
    int h = n / 2;
    double s1 = 0, s2 = 0;
    for (int i = 0; i < h; i++) { s1 += x[i]; s2 += x[i + h]; }
    double m1 = s1 / h, m2 = s2 / h, v1 = 0, v2 = 0;
    for (int i = 0; i < h; i++) { double d1 = x[i] - m1, d2 = x[i + h] - m2; v1 += d1 * d1; v2 += d2 * d2; }
    v1 /= h; v2 /= h;
    int z1 = 0, z2 = 0;
    for (int i = 0; i < h - 1; i++) {
        if ((x[i] - m1) * (x[i + 1] - m1) < 0) z1++;
        if ((x[i + h] - m2) * (x[i + h + 1] - m2) < 0) z2++;
    }
    double c1 = 0, c2 = 0;
    for (int i = 0; i < h - 1; i++) {
        c1 += (x[i] - m1) * (x[i + 1] - m1);
        c2 += (x[i + h] - m2) * (x[i + h + 1] - m2);
    }
    double ac1v = c1 / (h * v1 + 1e-9), ac2v = c2 / (h * v2 + 1e-9);
    double rm[MAXD], wm[5];
    for (int i = 0; i <= n - 5; i++) {
        memcpy(wm, x + i, sizeof(double) * 5);
        qsort(wm, 5, sizeof(double), cmpd);
        rm[i + 2] = wm[2];
    }
    rm[0] = rm[1] = rm[2];
    rm[n - 2] = rm[n - 1] = rm[n - 3];
    double rmx = 0;
    for (int i = 0; i < n; i++) { double a = fabs(x[i] - rm[i]); if (a > rmx) rmx = a; }
    ft[0] = mean; ft[1] = sqrt(var); ft[2] = mn; ft[3] = mx;
    ft[4] = mxdev / rsd; ft[5] = mxdif;
    ft[6] = m1; ft[7] = m2; ft[8] = fabs(m2 - m1);
    ft[9] = sqrt(v1); ft[10] = sqrt(v2);
    ft[11] = (double)z1; ft[12] = (double)z2;
    ft[13] = ac1v; ft[14] = ac2v; ft[15] = fabs(ac1v - ac2v);
    ft[16] = rmx / rsd;
    ft[17] = m4 / (var * var + 1e-9);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46455431) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F < 1 || F > 1024 || C < 1 || C > 256 || nw != 16 + 4L * (3L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F, *W = sd + F, *b = W + (long)F * C;
    int d = 64; /* feature window is the record itself; length checked per record below */
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double ft[1024], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d || (int)k > MAXD) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, ft);
        for (int c = 0; c < C; c++) sc[c] = (double)b[c];
        for (int j = 0; j < F; j++) {
            double z = (ft[j] - (double)mu[j]) / (double)sd[j];
            for (int c = 0; c < C; c++) sc[c] += z * (double)W[(long)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```