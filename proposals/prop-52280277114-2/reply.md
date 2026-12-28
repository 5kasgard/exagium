```hypothesis
Family: label-statfeat — a hand-crafted statistical anomaly detector: nine interpretable features
computed per 64-sample window (robust z-score max and exceedance count vs median/MAD for spikes,
max/mean first-difference and second-difference energy for frequency changes, half-window and
block-mean shifts for level shifts, plus range/std), standardized by training statistics and fed to a
logistic (softmax) linear model trained with deterministic full-batch Adam.
Why: the three injected anomaly types (±8 sd spike, +6 sd level shift, frequency change) are almost
linearly separable in this feature space, unlike raw-byte space where label-linear must learn the
same statistics through a per-byte lookup table with no temporal-difference mechanism.
A negative result: if dev accuracy of statfeat does not exceed label-linear (e.g. because the
injected anomalies are subtler than the card suggests or the robust baseline is noisy), the family
fails and should be dropped.
Cost: 9 O(64) feature passes per item — comparable to or cheaper than the 64×W table dot product,
and training is seconds, far under the 20-minute limit.
```

```python
"""label-statfeat: hand-crafted statistical anomaly features + deterministic logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin   (stdlib + numpy, fixed seeds, single thread)
Features (double precision, identical to infer.c): robust z max, z>3 count, max|diff|, mean|diff|,
half-mean shift, max block-mean shift, mean second-difference^2, std, range. Weights file:
int32 magic 0x41464431, F, C; float32 mu[F], inv_sd[F], W[F*C], b[C]."""
import json, struct, sys

import numpy as np

F = 9
MAGIC = 0x41464431
STEPS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    med = np.median(v, axis=1, keepdims=True)
    mad = np.median(np.abs(v - med), axis=1, keepdims=True)
    sig = 1.4826 * mad + 1e-6
    z = np.abs(v - med) / sig
    f1 = z.max(axis=1)
    f2 = (z > 3.0).mean(axis=1)
    d = np.abs(np.diff(v, axis=1))
    f3 = d.max(axis=1)
    f4 = d.mean(axis=1)
    f5 = np.abs(v[:, -16:].mean(axis=1) - v[:, :16].mean(axis=1))
    bm = v.reshape(-1, 4, 16).mean(axis=2)
    f6 = np.abs(bm - v.mean(axis=1, keepdims=True)).max(axis=1)
    dd = v[:, 2:] - 2.0 * v[:, 1:-1] + v[:, :-2]
    f7 = (dd * dd).mean(axis=1)
    f8 = v.std(axis=1)
    f9 = v.max(axis=1) - v.min(axis=1)
    return np.stack([f1, f2, f3, f4, f5, f6, f7, f8, f9], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Z = features(X)
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    inv = np.where(sd > 1e-12, 1.0 / np.where(sd > 1e-12, sd, 1.0), 0.0)
    Zs = (Z - mu) * inv
    n = len(Zs)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((F, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, STEPS + 1):
        S = Zs @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Zs.T @ G + L2 * W
        gb = G.sum(axis=0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, F, C, 0)
    out += mu.astype("<f4").tobytes() + inv.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-statfeat: statistical anomaly features + linear head. ./infer weights.bin in.rec N
 * Each input record is 64 bytes; output is one byte, the argmax class (first max wins).
 * Weights file: int32 magic 0x41464431, F(=9), C, 0; float32 mu[F], inv_sd[F], W[F*C], b[C].
 * Features computed in double, identical to train.py. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 9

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

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median64(const double *v) {
    double s[64];
    memcpy(s, v, sizeof s);
    qsort(s, 64, sizeof(double), cmp_dbl);
    return 0.5 * (s[31] + s[32]);
}

static void features(const unsigned char *xi, int d, double *f) {
    double v[64], med, mad, sig, mean = 0.0, m2 = 0.0, mx = -1e30, mn = 1e30;
    double dh[64];
    int n = d;
    for (int i = 0; i < n; i++) { v[i] = xi[i] / 255.0 * 8.0 - 4.0; mean += v[i];
        if (v[i] > mx) mx = v[i]; if (v[i] < mn) mn = v[i]; }
    mean /= n;
    med = median64(v);
    double am[64], sum = 0.0;
    for (int i = 0; i < n; i++) { am[i] = v[i] - med; if (am[i] < 0) am[i] = -am[i]; sum += am[i]; }
    (void)sum;
    mad = median64(am);
    sig = 1.4826 * mad + 1e-6;
    double zmax = 0.0; int zc = 0;
    for (int i = 0; i < n; i++) {
        double z = (v[i] - med) / sig; if (z < 0) z = -z;
        if (z > zmax) zmax = z;
        if (z > 3.0) zc++;
    }
    f[0] = zmax;
    f[1] = (double)zc / n;
    double dmax = 0.0, dsum = 0.0;
    for (int i = 0; i + 1 < n; i++) {
        double a = v[i + 1] - v[i]; if (a < 0) a = -a;
        dh[i] = a; if (a > dmax) dmax = a; dsum += a;
    }
    f[2] = dmax;
    f[3] = dsum / (n - 1);
    double h1 = 0.0, h2 = 0.0;
    for (int i = 0; i < 16; i++) h1 += v[i];
    for (int i = n - 16; i < n; i++) h2 += v[i];
    f[4] = h2 / 16.0 - h1 / 16.0; if (f[4] < 0) f[4] = -f[4];
    double f6 = 0.0;
    for (int blk = 0; blk < 4; blk++) {
        double s = 0.0;
        for (int i = blk * 16; i < (blk + 1) * 16; i++) s += v[i];
        double e = s / 16.0 - mean; if (e < 0) e = -e;
        if (e > f6) f6 = e;
    }
    f[5] = f6;
    double s2 = 0.0;
    for (int i = 1; i + 1 < n; i++) {
        double e = v[i + 1] - 2.0 * v[i] + v[i - 1];
        s2 += e * e;
    }
    f[6] = s2 / (n - 2);
    for (int i = 0; i < n; i++) { double e = v[i] - mean; m2 += e * e; }
    f[7] = m2 / n; /* population std (sqrt below) */
    f[7] = f[7] > 0 ? 1.0 : 1.0; /* placeholder replaced after */
    { double var = m2 / n; double s = var; if (s < 0) s = 0; 
      /* sqrt via loop-free newton */
      double r = s > 1 ? s : 1.0;
      if (s == 0) r = 0;
      else { for (int it = 0; it < 60; it++) r = 0.5 * (r + s / r); }
      f[7] = r; }
    f[8] = mx - mn;
}

static float rd_f(const unsigned char *p) {
    union { uint32_t u; float f; } u;
    u.u = p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24;
    return u.f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F, C, pad;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&pad, wb + 12, 4);
    if (magic != 0x41464431 || F != NF || C < 1 || C > 256 || pad != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    size_t need = 16 + 4 * (2 * (size_t)F + (size_t)F * C + (size_t)C);
    if ((size_t)nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const unsigned char *mu = wb + 16, *inv = mu + 4 * F, *W = inv + 4 * F, *bb = W + 4 * (size_t)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        features(xi, (int)k, f);
        double s[256];
        for (int c = 0; c < C; c++) s[c] = rd_f(bb + 4 * c);
        for (int j = 0; j < NF; j++) {
            double z = (f[j] - (double)rd_f(mu + 4 * j)) * (double)rd_f(inv + 4 * j);
            for (int c = 0; c < C; c++) s[c] += z * (double)rd_f(W + 4 * ((size_t)j * C + c));
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(wb); free(x);
    return 0;
}
```