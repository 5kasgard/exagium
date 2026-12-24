```hypothesis
Family: label-anofeat — hand-crafted anomaly features (robust spike score, half-window mean/std shift, max one-step jump, residual from a 5-point moving average, and 8-band Goertzel power ratios between the first and second half of the window) feeding a single logistic layer, with the decision threshold tuned on the tuning split.
Why: the three injected anomaly types (spike, level shift, frequency change) are each almost linearly separable in this feature space — a spike shows up in the robust max-deviation, a level shift in the mean-difference feature, a frequency change in the half-window spectral ratio features — whereas label-linear must learn byte-value lookup tables that cannot easily express comparisons between distant samples. Cost per item should be far below any table over 64×256 entries.
Falsifier: if tuning-split accuracy of the logistic-on-features model does not exceed the tuning-split accuracy of label-linear (or matches it at lower ns/item), the family does not help.
```

```python
"""label-anofeat: hand-crafted anomaly features + logistic layer for the anomaly card.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Feature vector per 64-byte window (bytes -> x = b*(8/255)-4):
  0 mean(half2)-mean(half1)            1 log(std(half2))-log(std(half1))
  2 max|x-median|                      3 max|x[i+1]-x[i]|
  4 max|x - ma5|                       5 std(all)
  6..13 log(Goertzel power ratio half2/half1) for k=1..8 (half length 32)
 14 argmax_k p1  15 argmax_k p2  16 log(p2max/p1max)
Weights: int32 magic 0x31464541, d, F, C; double mu[F], invsd[F], W[F], bias, thresh."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, STEPS = 1, 0.05, 1e-3, 4000
NF = 17
MAGIC = 0x31464541


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def goertzel(seg, k):
    w = 2.0 * math.pi * k / 32.0
    c = 2.0 * math.cos(w)
    s1 = s2 = 0.0
    for v in seg:
        s = v + c * s1 - s2
        s2 = s1
        s1 = s
    return s1 * s1 + s2 * s2 - c * s1 * s2


def feat1(b):
    x = [bi * (8.0 / 255.0) - 4.0 for bi in b]
    h1, h2 = x[:32], x[32:]
    m1 = sum(h1) / 32.0
    m2 = sum(h2) / 32.0
    v1 = sum((v - m1) * (v - m1) for v in h1) / 32.0
    v2 = sum((v - m2) * (v - m2) for v in h2) / 32.0
    s1, s2 = math.sqrt(v1), math.sqrt(v2)
    ma = sum(x) / 64.0
    va = sum((v - ma) * (v - ma) for v in x) / 64.0
    xs = sorted(x)
    med = (xs[31] + xs[32]) / 2.0
    spike = max(abs(v - med) for v in x)
    maxstep = max(abs(x[i + 1] - x[i]) for i in range(63))
    res = 0.0
    for i in range(64):
        lo, hi = max(0, i - 2), min(64, i + 3)
        m = sum(x[lo:hi]) / (hi - lo)
        d = abs(x[i] - m)
        if d > res:
            res = d
    p1 = [goertzel(h1, k) for k in range(1, 9)]
    p2 = [goertzel(h2, k) for k in range(1, 9)]
    a1 = max(range(8), key=lambda t: p1[t])
    a2 = max(range(8), key=lambda t: p2[t])
    f = [0.0] * NF
    f[0] = m2 - m1
    f[1] = math.log(s2 + 1e-3) - math.log(s1 + 1e-3)
    f[2] = spike
    f[3] = maxstep
    f[4] = res
    f[5] = math.sqrt(va)
    for k in range(8):
        f[6 + k] = math.log(p2[k] + 1e-9) - math.log(p1[k] + 1e-9)
    f[14] = float(a1)
    f[15] = float(a2)
    f[16] = math.log(max(p2) + 1e-9) - math.log(max(p1) + 1e-9)
    return f


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def main():
    json.load(open(sys.argv[1]))
    Xr = records(sys.argv[2])
    Xb = np.frombuffer(b"".join(Xr), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    F = np.array([feat1(row) for row in Xb])  # (n, NF)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    w = np.zeros(NF)
    b = 0.0
    mw = np.zeros(NF); vw = np.zeros(NF); mb = 0.0; vb = 0.0
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = p - y.astype(np.float64)
        gw = Z.T @ g / n + L2 * w
        gb = g.mean()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (math.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    # threshold tuned on the card's tuning split: last 20% of train.in, file order
    cut = n - n // 5
    Zt, yt = Z[cut:], y[cut:]
    p = 1.0 / (1.0 + np.exp(-(Zt @ w + b)))
    best_thr, best_acc = 0.5, -1.0
    for thr in [i / 100.0 for i in range(10, 91, 5)]:
        acc = ((p > thr).astype(np.int64) == yt).mean()
        if acc > best_acc:
            best_acc, best_thr = acc, thr
    out = struct.pack("<4i", MAGIC, 64, NF, 2)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += w.astype("<f8").tobytes()
    out += struct.pack("<2d", b, best_thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the same 17 hand-crafted features per 64-byte window and applies the
 * exported logistic layer with the stored threshold. Output: one byte per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 17
#define MAGIC 0x31464541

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

static double goertzel(const double *seg, int k) {
    double w = 2.0 * M_PI * k / 32.0, c = 2.0 * cos(w), s1 = 0.0, s2 = 0.0;
    for (int i = 0; i < 32; i++) {
        double s = seg[i] + c * s1 - s2;
        s2 = s1; s1 = s;
    }
    return s1 * s1 + s2 * s2 - c * s1 * s2;
}

static void features(const unsigned char *b, double *f) {
    double x[64], h1[32], h2[32], p1[8], p2[8], xs[64];
    for (int i = 0; i < 64; i++) x[i] = b[i] * (8.0 / 255.0) - 4.0;
    for (int i = 0; i < 32; i++) { h1[i] = x[i]; h2[i] = x[32 + i]; }
    double m1 = 0, m2 = 0;
    for (int i = 0; i < 32; i++) { m1 += h1[i]; m2 += h2[i]; }
    m1 /= 32.0; m2 /= 32.0;
    double v1 = 0, v2 = 0;
    for (int i = 0; i < 32; i++) { v1 += (h1[i]-m1)*(h1[i]-m1); v2 += (h2[i]-m2)*(h2[i]-m2); }
    v1 /= 32.0; v2 /= 32.0;
    double s1 = sqrt(v1), s2 = sqrt(v2);
    double ma = 0;
    for (int i = 0; i < 64; i++) ma += x[i];
    ma /= 64.0;
    double va = 0;
    for (int i = 0; i < 64; i++) va += (x[i]-ma)*(x[i]-ma);
    va /= 64.0;
    memcpy(xs, x, sizeof xs);
    qsort(xs, 64, sizeof(double), cmpd);
    double med = (xs[31] + xs[32]) / 2.0;
    double spike = 0;
    for (int i = 0; i < 64; i++) { double d = fabs(x[i]-med); if (d > spike) spike = d; }
    double maxstep = 0;
    for (int i = 0; i < 63; i++) { double d = fabs(x[i+1]-x[i]); if (d > maxstep) maxstep = d; }
    double res = 0;
    for (int i = 0; i < 64; i++) {
        int lo = i - 2 < 0 ? 0 : i - 2, hi = i + 3 > 64 ? 64 : i + 3;
        double m = 0;
        for (int j = lo; j < hi; j++) m += x[j];
        m /= (double)(hi - lo);
        double d = fabs(x[i] - m);
        if (d > res) res = d;
    }
    for (int k = 0; k < 8; k++) { p1[k] = goertzel(h1, k+1); p2[k] = goertzel(h2, k+1); }
    int a1 = 0, a2 = 0;
    for (int k = 1; k < 8; k++) { if (p1[k] > p1[a1]) a1 = k; if (p2[k] > p2[a2]) a2 = k; }
    double mp1 = p1[a1], mp2 = p2[a2];
    f[0] = m2 - m1;
    f[1] = log(s2 + 1e-3) - log(s1 + 1e-3);
    f[2] = spike;
    f[3] = maxstep;
    f[4] = res;
    f[5] = sqrt(va);
    for (int k = 0; k < 8; k++) f[6+k] = log(p2[k] + 1e-9) - log(p1[k] + 1e-9);
    f[14] = (double)a1;
    f[15] = (double)a2;
    f[16] = log(mp2 + 1e-9) - log(mp1 + 1e-9);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    long need = 16 + (long)NF * 2 * 8 + (long)NF * 8 + 2 * 8;
    if (nw < need) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t magic, d, F, C;
    memcpy(&magic, wb, 4); memcpy(&d, wb+4, 4); memcpy(&F, wb+8, 4); memcpy(&C, wb+12, 4);
    if (magic != MAGIC || d != 64 || F != NF || C != 2) { fprintf(stderr, "bad weights\n"); return 3; }
    const double *mu = (const double *)(wb + 16);
    const double *invsd = mu + NF;
    const double *W = invsd + NF;
    const double *tail = W + NF;
    double bias = tail[0], thr = tail[1];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, f);
        double z = bias;
        for (int j = 0; j < NF; j++) z += W[j] * ((f[j] - mu[j]) * invsd[j]);
        double p = 0.5 + 0.5 * tanh(0.5 * z); /* = 1/(1+exp(-z)) */
        unsigned char out = p > thr ? 1 : 0;
        putchar(out);
    }
    return 0;
}
```