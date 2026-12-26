```hypothesis
Family: label-smoothfeat — a "smoothed-residual statistic" linear scorer. Each 64-sample window is decoded to doubles; a 3-point running-median removes the smooth sinusoid, and ~35 cheap statistics of the residual (max/mean/rms/argmax residual, first/second differences, half-window means, variances and zero-crossing rates, 3-frequency band energies per half, lag-1 autocorrelation, order statistics of |residual|) are fed to a standardized linear model with quadratic terms, trained by deterministic full-batch Adam.
Why it should do well: spikes and level shifts appear as extreme median-filter residuals and half-window mean shifts; frequency changes appear in band-energy and zero-crossing asymmetries. These are the exact physical signatures of the three injected anomaly types, so a linear head on them should approach the 0.975–0.986 feature-engineered front while inference is one pass of O(64) scalar math plus a 35-feature dot product — well under the 2394 in/item of label-linear.
Failure signature: dev accuracy at or below the ~0.955 floor region, or no better than majority, would show the handcrafted statistics miss the generator's anomaly modes.
```

```python
"""label-smoothfeat: median-filter residual statistics + quadratic logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG, single thread)
Features are computed on decoded values v = x*8/255 - 4. Weights file:
int32 magic 0x31465341, int32 nfeat(=35), then float64 mu[n], sd[n], w1[n], w2[n], bias."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, struct, sys
import numpy as np

MAGIC = 0x31465341
NF = 35
LR, L2, ITERS = 0.05, 1e-4, 3000


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    L = np.concatenate([V[:, :1], V[:, :-1]], axis=1)
    R = np.concatenate([V[:, 1:], V[:, -1:]], axis=1)
    med = np.maximum(np.minimum(L, V), np.minimum(np.maximum(L, V), R))
    r = V - med
    ar = np.abs(r)
    d1 = V[:, 1:] - V[:, :-1]
    ad1 = np.abs(d1)
    d2 = V[:, 2:] - 2.0 * V[:, 1:-1] + V[:, :-2]
    n = V.shape[0]
    F = np.empty((n, NF))
    F[:, 0] = ar.max(1)
    F[:, 1] = ar.mean(1)
    F[:, 2] = np.sqrt((r * r).mean(1))
    F[:, 3] = ar.argmax(1) / 63.0
    F[:, 4] = ad1.max(1)
    F[:, 5] = ad1.mean(1)
    F[:, 6] = ad1.argmax(1) / 62.0
    F[:, 7] = np.abs(d2).max(1)
    F[:, 8] = np.abs(d2).mean(1)
    F[:, 9] = V.mean(1)
    F[:, 10] = V.std(1)
    m1 = V[:, :32].mean(1)
    m2 = V[:, 32:].mean(1)
    F[:, 11] = m1
    F[:, 12] = m2
    F[:, 13] = m2 - m1
    sd1 = V[:, :32].std(1)
    sd2 = V[:, 32:].std(1)
    F[:, 14] = sd1
    F[:, 15] = sd2
    F[:, 16] = sd2 - sd1
    zc1 = (r[:, :31] * r[:, 1:32] < 0).sum(1)
    zc2 = (r[:, 32:63] * r[:, 33:] < 0).sum(1)
    F[:, 17] = zc1 / 31.0
    F[:, 18] = zc2 / 31.0
    F[:, 19] = (zc2 - zc1) / 31.0
    j = np.arange(64)
    for qi, q in enumerate((2, 4, 8)):
        w = 2.0 * np.pi * q * j / 64.0
        for h, sl in enumerate((slice(0, 32), slice(32, 64))):
            a = (V[:, sl] * np.cos(w[sl])).sum(1)
            b = (V[:, sl] * np.sin(w[sl])).sum(1)
            F[:, 20 + qi + 3 * h] = np.sqrt(a * a + b * b) / 32.0
    for qi in range(3):
        F[:, 26 + qi] = F[:, 23 + qi] - F[:, 20 + qi]
    num = (d1[:, :-1] * d1[:, 1:]).sum(1)
    den = (d1 * d1).sum(1)
    F[:, 29] = num / (den + 1e-12)
    F[:, 30] = V.min(1)
    F[:, 31] = V.max(1)
    sar = np.sort(ar, axis=1)
    F[:, 32] = sar[:, -2]
    F[:, 33] = sar[:, -3]
    F[:, 34] = sar[:, -8:].mean(1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-8] = 1.0
    Z0 = (F - mu) / sd
    Z = np.concatenate([Z0, Z0 * Z0], axis=1)
    n, k = Z.shape
    w = np.zeros(k)
    b = 0.0
    m = np.zeros(k)
    v = np.zeros(k)
    mb = vb = 0.0
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = p - y
        gw = Z.T @ g / n + L2 * w
        gb = g.mean()
        m = 0.9 * m + 0.1 * gw
        v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        c1 = 1.0 - 0.9 ** t
        c2 = 1.0 - 0.999 ** t
        w -= LR * (m / c1) / (np.sqrt(v / c2) + 1e-8)
        b -= LR * (mb / c1) / (np.sqrt(vb / c2) + 1e-8)
    out = struct.pack("<ii", MAGIC, NF)
    out += mu.astype("<f8").tobytes()
    out += sd.astype("<f8").tobytes()
    out += w[:NF].astype("<f8").tobytes()
    out += w[NF:].astype("<f8").tobytes()
    out += np.array([b], dtype="<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-smoothfeat: ./infer weights.bin in.rec N
 * Recomputes the 35 residual-statistic features in double precision and applies a
 * quadratic logistic head. Weights file: int32 magic 0x31465341, int32 nfeat,
 * float64 mu[n], sd[n], w1[n], w2[n], bias. Output: one byte (class 0/1) per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 35
static const double PI = 3.141592653589793;
static const int QS[3] = {2, 4, 8};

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

static double med3(double a, double b, double c) {
    return fmax(fmin(a, b), fmin(fmax(a, b), c));
}

static void feat(const unsigned char *xi, double *F) {
    double v[64], r[64], ar[64], d1[63], d2[62], tmp[64], tops[8];
    for (int j = 0; j < 64; j++) v[j] = xi[j] * (8.0 / 255.0) - 4.0;
    for (int j = 0; j < 64; j++) {
        double L = v[j > 0 ? j - 1 : 0], R = v[j < 63 ? j + 1 : 63];
        r[j] = v[j] - med3(L, v[j], R);
        ar[j] = fabs(r[j]);
    }
    for (int j = 0; j < 63; j++) d1[j] = v[j + 1] - v[j];
    for (int j = 1; j < 63; j++) d2[j - 1] = v[j + 1] - 2.0 * v[j] + v[j - 1];
    double mx = ar[0], s = 0, s2 = 0;
    int am = 0;
    for (int j = 0; j < 64; j++) {
        s += ar[j]; s2 += r[j] * r[j];
        if (ar[j] > mx) { mx = ar[j]; am = j; }
    }
    F[0] = mx; F[1] = s / 64.0; F[2] = sqrt(s2 / 64.0); F[3] = (double)am / 63.0;
    double md1 = fabs(d1[0]);
    int ad = 0;
    s = 0;
    for (int j = 0; j < 63; j++) {
        double a = fabs(d1[j]); s += a;
        if (a > md1) { md1 = a; ad = j; }
    }
    F[4] = md1; F[5] = s / 63.0; F[6] = (double)ad / 62.0;
    double md2 = 0;
    s = 0;
    for (int j = 0; j < 62; j++) {
        double a = fabs(d2[j]);
        if (a > md2) md2 = a;
        s += a;
    }
    F[7] = md2; F[8] = s / 62.0;
    s = 0;
    double mn = v[0], mv = v[0];
    for (int j = 0; j < 64; j++) {
        s += v[j];
        if (v[j] < mn) mn = v[j];
        if (v[j] > mv) mv = v[j];
    }
    double mean = s / 64.0;
    s2 = 0;
    for (int j = 0; j < 64; j++) s2 += (v[j] - mean) * (v[j] - mean);
    F[9] = mean; F[10] = sqrt(s2 / 64.0);
    double s1 = 0;
    for (int j = 0; j < 32; j++) s1 += v[j];
    double m1 = s1 / 32.0, m2 = (s - s1) / 32.0;
    F[11] = m1; F[12] = m2; F[13] = m2 - m1;
    s2 = 0;
    for (int j = 0; j < 32; j++) s2 += (v[j] - m1) * (v[j] - m1);
    double q1 = sqrt(s2 / 32.0);
    s2 = 0;
    for (int j = 32; j < 64; j++) s2 += (v[j] - m2) * (v[j] - m2);
    double q2 = sqrt(s2 / 32.0);
    F[14] = q1; F[15] = q2; F[16] = q2 - q1;
    int z1 = 0, z2 = 0;
    for (int j = 0; j < 31; j++) if (r[j] * r[j + 1] < 0) z1++;
    for (int j = 32; j < 63; j++) if (r[j] * r[j + 1] < 0) z2++;
    F[17] = (double)z1 / 31.0; F[18] = (double)z2 / 31.0; F[19] = (double)(z2 - z1) / 31.0;
    int fi = 20;
    for (int qi = 0; qi < 3; qi++) {
        for (int h = 0; h < 2; h++) {
            double a = 0, b = 0;
            for (int j = h * 32; j < h * 32 + 32; j++) {
                double w = 2.0 * PI * QS[qi] * j / 64.0;
                a += v[j] * cos(w); b += v[j] * sin(w);
            }
            F[fi++] = sqrt(a * a + b * b) / 32.0;
        }
    }
    for (int qi = 0; qi < 3; qi++) F[26 + qi] = F[23 + qi] - F[20 + qi];
    double num = 0, den = 0;
    for (int j = 0; j < 62; j++) { num += d1[j] * d1[j + 1]; den += d1[j] * d1[j]; }
    den += d1[62] * d1[62];
    F[29] = num / (den + 1e-12);
    F[30] = mn; F[31] = mv;
    for (int j = 0; j < 64; j++) tmp[j] = ar[j];
    for (int t = 0; t < 8; t++) {
        int bi = 0;
        for (int j = 1; j < 64; j++) if (tmp[j] > tmp[bi]) bi = j;
        tops[t] = tmp[bi];
        tmp[bi] = -1e300;
    }
    F[32] = tops[1]; F[33] = tops[2];
    s = 0;
    for (int t = 0; t < 8; t++) s += tops[t];
    F[34] = s / 8.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw != 8 + 8L * NF * 4 + 8) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4);
    memcpy(&nf, wb + 4, 4);
    if (magic != 0x31465341 || nf != NF) { fprintf(stderr, "bad weights\n"); return 3; }
    const double *mu = (const double *)(wb + 8);
    const double *sd = mu + NF;
    const double *w1 = sd + NF;
    const double *w2 = w1 + NF;
    double bias;
    memcpy(&bias, wb + 8 + 8L * NF * 4, 8);
    for (int i = 0; i < NF; i++) if (!(sd[i] > 0.0)) { fprintf(stderr, "bad sd\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        feat(xi, F);
        double logit = bias;
        for (int t = 0; t < NF; t++) {
            double z = (F[t] - mu[t]) / sd[t];
            logit += w1[t] * z + w2[t] * z * z;
        }
        unsigned char out = logit > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```