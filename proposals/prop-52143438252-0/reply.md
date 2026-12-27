```hypothesis
Family: residual-statistic + logistic ("label-anofeat"). Instead of feeding raw bytes to a linear table, extract 12 handcrafted statistics designed for the three anomaly modes: robust residuals vs a moving-median smoother (catches ±8sd spikes), split-half means and max moving-mean step (catches level shifts), and zero-crossing rate / lag-1 autocorrelation per half (catches frequency changes), plus roughness stats. A logistic head on standardized features should beat label-linear, whose raw-byte linear weights must separately learn each phase-aligned spike/shift pattern, while this family's features are phase-invariant. Cost per item is a few hundred ns in C (median5 + scans over 64 samples), likely below label-linear's 64×256 table walk. Falsifier: if dev accuracy of the feature model is <= label-linear, the injected anomalies are being detected by position-specific byte patterns the handcrafted features miss.
```
```python
"""label-anofeat: phase-invariant residual/roughness/spectral-change features + logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features per 64-sample window v = (byte-127.5)*8/255:
 robust residual r = v - moving_median5(v): mean|r|, max|r|, std(r)
 roughness: max |second difference|, max |first difference|, std of first differences
 level shift: mean(h1)-mean(h2); max step |mean8(i+8)-mean8(i)|
 frequency change: zero-crossing rate and lag-1 autocorr of each half
Weights: int32 magic 0x41464531, nf; float32 mu[nf], sd[nf], w[nf], bias."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, ITERS = 1, 0.5, 1e-3, 4000
NF = 12


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def med5(v):
    n = len(v)
    out = np.empty(n)
    for i in range(n):
        lo, hi = max(0, i - 2), min(n, i + 3)
        out[i] = np.median(v[lo:hi])
    return out


def feats(Xb):
    X = (Xb.astype(np.float64) - 127.5) * (8.0 / 255.0)
    n, d = X.shape
    F = np.zeros((n, NF))
    for i in range(n):
        v = X[i]
        h1, h2 = v[:d // 2], v[d // 2:]
        m = med5(v)
        r = v - m
        dv = np.diff(v)
        d2 = v[2:] - 2 * v[1:-1] + v[:-2]
        s1 = np.convolve(v, np.ones(8) / 8.0, mode="valid")
        step = np.abs(s1[8:] - s1[:-8]).max() if len(s1) > 8 else 0.0

        def zc(h):
            z = h - h.mean()
            return float(np.mean(np.diff(np.signbit(z)) != 0))

        def ac1(h):
            z = h - h.mean()
            den = float(np.dot(z, z))
            return float(np.dot(z[:-1], z[1:]) / den) if den > 0 else 0.0

        F[i] = [np.abs(r).mean(), np.abs(r).max(), r.std(),
                np.abs(d2).max(), np.abs(dv).max(), dv.std(),
                h1.mean() - h2.mean(), step,
                zc(h1), zc(h2), ac1(h1), ac1(h2)]
    return F


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    n = len(Z)
    Zb = np.hstack([Z, np.ones((n, 1))])
    w = np.zeros(NF + 1)
    rng = np.random.default_rng(SEED)  # fixed, kept for determinism of any future use
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-Zb @ w))
        g = Zb.T @ (p - y) / n
        g[:NF] += L2 * w[:NF]
        w -= LR * g
    out = struct.pack("<ii", 0x41464531, NF)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w[:NF].astype("<f4").tobytes() + struct.pack("<f", float(w[NF]))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the 12 features per 64-byte window and applies a logistic head.
 * Weights: int32 magic 0x41464531, nf; float32 mu[nf], sd[nf], w[nf], bias. Output: one byte per record. */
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

#define NF 12

static int fcmp(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

/* features into F[0..11]; d must be >= 16 and even */
static void features(const unsigned char *xb, int d, double *F) {
    double v[1024], med[1024], s1[1024];
    if (d > 1024) d = 1024;
    for (int i = 0; i < d; i++) v[i] = ((double)xb[i] - 127.5) * (8.0 / 255.0);
    for (int i = 0; i < d; i++) {
        int lo = i - 2 < 0 ? 0 : i - 2, hi = i + 3 > d ? d : i + 3, m = hi - lo;
        float win[5];
        for (int j = 0; j < m && j < 5; j++) win[j] = (float)v[lo + j];
        qsort(win, m < 5 ? m : 5, sizeof(float), fcmp);
        med[i] = m % 2 ? win[m / 2] : 0.5 * (win[m / 2 - 1] + win[m / 2]);
    }
    double sum = 0; for (int i = 0; i < d; i++) sum += v[i];
    double mean = sum / d;
    int h = d / 2;
    double a1 = 0, a2 = 0, rs = 0, rss = 0, dvmean = 0, dvs = 0, m1 = 0, m2 = 0;
    double maxr = 0, maxd2 = 0, maxdv = 0, maxstep = 0;
    for (int i = 0; i < d; i++) {
        double r = v[i] - med[i];
        rs += fabs(r); rss += r * r; if (fabs(r) > maxr) maxr = fabs(r);
        if (i >= 2) { double dd = v[i] - 2 * v[i - 1] + v[i - 2]; if (fabs(dd) > maxd2) maxd2 = fabs(dd); }
        if (i >= 8 && i + 8 <= d) {
            double u = 0, w = 0;
            for (int j = i - 8; j < i; j++) u += v[j];
            for (int j = i; j < i + 8; j++) w += v[j];
            double st = fabs(w / 8.0 - u / 8.0);
            if (st > maxstep) maxstep = st;
        }
    }
    for (int i = 1; i < d; i++) { dvmean += v[i] - v[i - 1]; if (fabs(v[i] - v[i - 1]) > maxdv) maxdv = fabs(v[i] - v[i - 1]); }
    dvmean /= (d - 1);
    for (int i = 1; i < d; i++) { double e = v[i] - v[i - 1] - dvmean; dvs += e * e; }
    dvs = sqrt(dvs / (d - 1));
    for (int i = 0; i < h; i++) { a1 += v[i]; m1 += v[i]; a2 += v[h + i]; m2 += v[h + i]; }
    m1 /= h; m2 /= h;
    double z1[512], z2[512], s11 = 0, s22 = 0, c1 = 0, c2 = 0;
    for (int i = 0; i < h; i++) { z1[i] = v[i] - m1; z2[i] = v[h + i] - m2; s11 += z1[i] * z1[i]; s22 += z2[i] * z2[i]; }
    for (int i = 1; i < h; i++) { c1 += z1[i] * z1[i - 1]; c2 += z2[i] * z2[i - 1]; }
    double zc1 = 0, zc2 = 0;
    for (int i = 1; i < h; i++) { zc1 += (z1[i] < 0) != (z1[i - 1] < 0); zc2 += (z2[i] < 0) != (z2[i - 1] < 0); }
    F[0] = rs / d; F[1] = maxr; F[2] = sqrt(fmax(rss / d - (rs / d) * (rs / d), 0.0));
    F[3] = maxd2; F[4] = maxdv; F[5] = dvs;
    F[6] = m1 - m2; F[7] = maxstep;
    F[8] = zc1 / (h - 1); F[9] = zc2 / (h - 1);
    F[10] = s11 > 0 ? c1 / s11 : 0; F[11] = s22 > 0 ? c2 / s22 : 0;
    (void)mean; (void)a1; (void)a2; (void)s1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x31 || wb[1] != 0x45 || wb[2] != 0x46 || wb[3] != 0x41) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf; memcpy(&nf, wb + 4, 4);
    if (nf != NF || nw != 8 + 4L * (3 * NF + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + NF, *w = sd + NF;
    float bias; memcpy(&bias, w + NF, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < 16 || k % 2) { fprintf(stderr, "item %ld has %u bytes\n", i, k); return 3; }
        double F[NF];
        features(xi, (int)k, F);
        double z = bias;
        for (int j = 0; j < NF; j++) z += w[j] * (F[j] - mu[j]) / (sd[j] > 0 ? sd[j] : 1.0);
        unsigned char out = z > 0.0 ? 1 : 0;
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```