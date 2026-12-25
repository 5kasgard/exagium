```hypothesis
Family: label-featres — a feature-based linear scorer. Instead of per-byte lookup tables (label-linear), train.py decodes the 64 bytes to floats, engineers 33 anomaly-sensitive features (location/spread, diff stats, max deviation from the median, half-mean shift, max second difference, per-frequency Goertzel amplitudes of the two halves plus their imbalance ratio for 8 integer frequencies, and the max residual after projecting out the strongest sinusoid), z-scores them, and fits a deterministic zero-init logistic regression (Adam, full batch, no RNG). infer.c recomputes the same features in C with precomputed cos/sin tables and applies the linear weights.
Why it should win: the three anomaly types (spike, level shift, frequency change) are almost linearly separable in this feature space, while a per-byte table model must learn them implicitly from 64 z-scored byte tables; features also give a much cheaper and more stable decision boundary from only 4000 examples.
Cost: ~a few hundred ns per item (8 Goertzel frequencies over 64 samples), well under label-linear's 64×W table walk for any real W.
Falsification: if dev accuracy does not exceed label-linear's (or cost per item is not lower at equal accuracy), the feature set does not capture the injected anomalies and the family should be dropped.
```

```python
"""label-featres: engineered-feature logistic regression for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: zero init, no RNG)
Features (on decoded floats x = b/255*8-4): mean, std, mean|diff|, std diff, max|x-median|,
|mean2-mean1|, max|2nd diff|, max-min; for f in {2,3,4,5,6,8,10,13} (cycles/window):
Goertzel amplitude of each half, imbalance ratio; plus max residual after removing the
strongest full-window sinusoid (scaled by std).
Format: int32 magic 0x46454131, nfeat, C, pad; float32 mu[nf], sd[nf], W[nf][C], b[C]."""
import json, math, struct, sys

import numpy as np

FREQS = [2, 3, 4, 5, 6, 8, 10, 13]
EPOCHS, LR, L2 = 500, 0.05, 1e-3
MAGIC = 0x46454131


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n, 64) float64 decoded
    n, d = X.shape
    half = d // 2
    dx = np.diff(X, axis=1)
    d2 = np.diff(X, 2, axis=1)
    mean = X.mean(axis=1)
    std = X.std(axis=1) + 1e-9
    med = np.median(X, axis=1)
    f = [mean, X.std(axis=1), np.abs(dx).mean(axis=1), dx.std(axis=1),
         np.abs(X - med[:, None]).max(axis=1),
         np.abs(X[:, half:].mean(axis=1) - X[:, :half].mean(axis=1)),
         np.abs(d2).max(axis=1), X.max(axis=1) - X.min(axis=1)]
    t = np.arange(d)
    t1 = np.arange(half)
    amps = []
    for fq in FREQS:
        th1 = 2 * math.pi * fq * t1 / half
        c1, s1 = np.cos(th1), np.sin(th1)
        a1 = 2.0 / half * np.hypot(X[:, :half] @ c1, X[:, :half] @ s1)
        a2 = 2.0 / half * np.hypot(X[:, half:] @ c1, X[:, half:] @ s1)
        amps.append(a1); amps.append(a2)
        f.append(np.abs(a2 - a1) / (a1 + a2 + 1e-9))
    th = 2 * math.pi * np.outer(t, FREQS) / d
    C_, S_ = np.cos(th), np.sin(th)                      # (64, 8)
    full = 2.0 / d * np.hypot(X @ C_, X @ S_)            # (n, 8)
    best = full.argmax(axis=1)
    rows = np.arange(n)
    cc = (X * C_[:, best]).sum(axis=1) / (d / 2.0)
    ss = (X * S_[:, best]).sum(axis=1) / (d / 2.0)
    cb = C_[:, best]; sb = S_[:, best]
    resid = np.abs(X - cc[:, None] * cb - ss[:, None] * sb).max(axis=1) / std
    f.append(resid)
    return np.stack(f, axis=1)                            # (n, 33)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Xf = (X.astype(np.float64) / 255.0) * 8.0 - 4.0
    F = features(Xf)
    mu, sd = F.mean(axis=0), F.std(axis=0) + 1e-9
    Z = (F - mu) / sd
    n, k = Z.shape
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((k, C)); b = np.zeros(C)
    mw = np.zeros_like(W); vw = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, EPOCHS + 1):
        S = Z @ W + b
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gw = Z.T @ G + L2 * W
        gb = G.sum(axis=0)
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, k, C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featres: engineered-feature logistic scorer. ./infer weights.bin in.rec N
 * Input records: 64 bytes each. Output: one byte, the argmax class (first max wins).
 * Weights: int32 magic 0x46454131, nfeat, C, pad; float32 mu[nf], sd[nf], W[nf][C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 33
static const int FREQS[8] = {2, 3, 4, 5, 6, 8, 10, 13};
static double c1[8][32], s1[8][32], cf[8][64], sf[8][64];

static void init_tables(void) {
    for (int i = 0; i < 8; i++) {
        for (int t = 0; t < 32; t++) {
            double a = 2.0 * M_PI * FREQS[i] * t / 32.0;
            c1[i][t] = cos(a); s1[i][t] = sin(a);
        }
        for (int t = 0; t < 64; t++) {
            double a = 2.0 * M_PI * FREQS[i] * t / 64.0;
            cf[i][t] = cos(a); sf[i][t] = sin(a);
        }
    }
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void feats(const unsigned char *xb, double *f) {
    double x[64];
    for (int t = 0; t < 64; t++) x[t] = xb[t] / 255.0 * 8.0 - 4.0;
    double mean = 0, m2 = 0;
    for (int t = 0; t < 64; t++) mean += x[t];
    mean /= 64.0;
    for (int t = 0; t < 64; t++) m2 += (x[t] - mean) * (x[t] - mean);
    double std = sqrt(m2 / 64.0) + 1e-9;
    double sd_copy[64];
    memcpy(sd_copy, x, sizeof x);
    qsort(sd_copy, 64, sizeof(double), cmpd);
    double med = 0.5 * (sd_copy[31] + sd_copy[32]);
    double mad = 0;
    for (int t = 0; t < 64; t++) { double r = fabs(x[t] - med); if (r > mad) mad = r; }
    double m1a = 0, m1b = 0;
    for (int t = 0; t < 32; t++) { m1a += x[t]; m1b += x[32 + t]; }
    m1a /= 32.0; m1b /= 32.0;
    double amd = 0, sdd = 0, dm[63], dsum = 0;
    for (int t = 0; t < 63; t++) dm[t] = x[t + 1] - x[t];
    for (int t = 0; t < 63; t++) { amd += fabs(dm[t]); dsum += dm[t]; }
    amd /= 63.0; dsum /= 63.0;
    for (int t = 0; t < 63; t++) sdd += (dm[t] - dsum) * (dm[t] - dsum);
    sdd = sqrt(sdd / 63.0);
    double md2 = 0, mn = x[0], mx = x[0];
    for (int t = 0; t < 62; t++) {
        double v = fabs(x[t + 2] - 2 * x[t + 1] + x[t]);
        if (v > md2) md2 = v;
    }
    for (int t = 0; t < 64; t++) { if (x[t] < mn) mn = x[t]; if (x[t] > mx) mx = x[t]; }
    int k = 0;
    f[k++] = mean; f[k++] = std; f[k++] = amd; f[k++] = sdd;
    f[k++] = mad; f[k++] = fabs(m1b - m1a); f[k++] = md2; f[k++] = mx - mn;
    double fullamp[8];
    for (int i = 0; i < 8; i++) {
        double ra = 0, ia = 0, rb = 0, ib = 0;
        for (int t = 0; t < 32; t++) {
            ra += x[t] * c1[i][t]; ia += x[t] * s1[i][t];
            rb += x[32 + t] * c1[i][t]; ib += x[32 + t] * s1[i][t];
        }
        double a1 = 2.0 / 32.0 * hypot(ra, ia), a2 = 2.0 / 32.0 * hypot(rb, ib);
        f[k++] = a1; f[k++] = a2;
        f[k++] = fabs(a2 - a1) / (a1 + a2 + 1e-9);
        double rf = 0, iff = 0;
        for (int t = 0; t < 64; t++) { rf += x[t] * cf[i][t]; iff += x[t] * sf[i][t]; }
        fullamp[i] = 2.0 / 64.0 * hypot(rf, iff);
    }
    int best = 0;
    for (int i = 1; i < 8; i++) if (fullamp[i] > fullamp[best]) best = i;
    double cc = 0, ss = 0;
    for (int t = 0; t < 64; t++) { cc += x[t] * cf[best][t]; ss += x[t] * sf[best][t]; }
    cc /= 32.0; ss /= 32.0;
    double rmax = 0;
    for (int t = 0; t < 64; t++) {
        double r = fabs(x[t] - cc * cf[best][t] - ss * sf[best][t]) / std;
        if (r > rmax) rmax = r;
    }
    f[k++] = rmax;
}

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    init_tables();
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46454131) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], C = hd[3];
    if (nf != NF || C != 2 || nw != 16L + 4L * (2 * nf + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + nf;
    const float *W = sd + nf, *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        const unsigned char *r = x + pos + 4; pos += 4 + k;
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        feats(r, f);
        double s[2] = {b[0], b[1]};
        for (int j = 0; j < nf; j++) {
            double z = ((f[j] - (double)mu[j]) / (double)sd[j]);
            s[0] += z * (double)W[j * 2];
            s[1] += z * (double)W[j * 2 + 1];
        }
        unsigned char best = s[1] > s[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```