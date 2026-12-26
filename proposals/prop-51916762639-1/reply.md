```hypothesis
Family: label-featlog — hand-crafted signal features + logistic regression, distinct from all listed families (tables/GBDT/kNN/n-gram/WiSARD). The anomaly types are simple, physically structured corruptions of a smooth noisy sinusoid: an impulse spike (huge point residual and lag diff), a level shift (asymmetric split means), a frequency change (half-window DFT peak mismatch). A small fixed feature vector (smoothed-residual max, max consecutive diff, max split-mean difference, half-window spectral mismatch, high-frequency energy ratio, one-step linear-prediction residual, mean, std) should separate classes with far fewer effective parameters than a 64x256 table linear model, so it should beat label-linear on dev accuracy and cost far less per item (8 features vs 64 table lookups × many units). Falsification: if dev accuracy of the feature model is at or below label-linear's (or below the 0.895 majority floor), the feature set is missing the discriminative structure and the family fails.
```
```python
"""label-featlog: hand-crafted signal features + logistic regression for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features are computed on decoded values v = x/255*8 - 4:
  f0 mean, f1 std, f2 max |v - moving_avg(9)|, f3 max |v[j]-v[j-1]|,
  f4 max split-mean difference over cuts 16/24/32/40/48,
  f5 max |normalized half-DFT magnitude difference| (k=1..10),
  f6 high-frequency energy ratio (DFT k=5..12 over k=1..12, full window),
  f7 max |one-step linear extrapolation residual|.
Weights: int32 magic 0x46454131, nf, C; float32 mu[nf], sd[nf], W[nf*C], b[C]."""
import json, struct, sys

import numpy as np

SEED, STEPS, LR, L2 = 1, 4000, 0.5, 1e-3
NF = 8
HALF_CUTS = (16, 24, 32, 40, 48)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dft_mags(v, ks):
    # magnitudes of DFT of v at wavenumbers ks (v length 32 or 64)
    n = len(v)
    j = np.arange(n)
    return np.abs(np.exp(-2j * np.pi * np.outer(ks, j) / n) @ v)


def features(X):
    # X: (n, 64) uint8 -> (n, NF) float64
    V = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, d = V.shape
    F = np.empty((n, NF))
    F[:, 0] = V.mean(1)
    F[:, 1] = V.std(1)
    # f2: residual vs centered moving average width 9 (clamped edges)
    csum = np.concatenate([np.zeros((n, 1)), np.cumsum(V, 1)], 1)
    res = np.empty_like(V)
    for j in range(d):
        a, b = max(0, j - 4), min(d, j + 5)
        m = (csum[:, b] - csum[:, a]) / (b - a)
        res[:, j] = np.abs(V[:, j] - m)
    F[:, 2] = res.max(1)
    F[:, 3] = np.abs(np.diff(V, 1)).max(1)
    # f4: max split-mean difference
    csum2 = np.concatenate([np.zeros((n, 1)), np.cumsum(V, 1)], 1)
    best = np.zeros(n)
    for cut in HALF_CUTS:
        m1 = csum2[:, cut] / cut
        m2 = (csum2[:, d] - csum2[:, cut]) / (d - cut)
        best = np.maximum(best, np.abs(m1 - m2))
    F[:, 4] = best
    # f5: half-window spectral mismatch at k=1..10
    ks = np.arange(1, 11)
    m5 = np.zeros(n)
    for i in range(n):
        m1 = dft_mags(V[i, :32], ks); m2 = dft_mags(V[i, 32:], ks)
        s1, s2 = m1.sum(), m2.sum()
        if s1 > 0: m1 /= s1
        if s2 > 0: m2 /= s2
        m5[i] = np.abs(m1 - m2).max()
    F[:, 5] = m5
    # f6: high-frequency energy ratio, full window, k=1..12
    ks2 = np.arange(1, 13)
    m = dft_mags(V.T, ks2).T  # (n, 12)
    p = m ** 2
    F[:, 6] = p[:, 4:].sum(1) / np.maximum(p.sum(1), 1e-12)
    # f7: one-step linear extrapolation residual
    r = np.abs(V[:, 2:] - 2 * V[:, 1:-1] + V[:, :-2])
    F[:, 7] = r.max(1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    mu, sd = F.mean(0), F.std(0); sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n = len(Z)
    Zb = np.concatenate([Z, np.ones((n, 1))], 1)
    Y = np.zeros((n, C)); Y[np.arange(n), y] = 1.0
    W = np.zeros((NF + 1, C))
    rng = np.random.default_rng(SEED)  # kept for determinism of any future randomness
    for _ in range(STEPS):
        S = Zb @ W
        S -= S.max(1, keepdims=True)
        P = np.exp(S); P /= P.sum(1, keepdims=True)
        G = Zb.T @ (P - Y) / n + L2 * W
        W -= LR * G
    out = struct.pack("<4i", 0x46454131, NF, C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-featlog: ./infer weights.bin in.rec N
 * Recomputes the same 8 signal features as train.py (double math) and applies a
 * linear classifier. Weights: int32 magic 0x46454131, nf, C, pad; float32 mu[nf],
 * sd[nf], W[(nf+1)*C] (last row = bias). Output: one byte per record, the class. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 8
#define D 64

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

/* magnitude of DFT of v (length n) at wavenumber k */
static double dft_mag(const double *v, int n, int k) {
    double re = 0.0, im = 0.0;
    for (int j = 0; j < n; j++) {
        double a = -2.0 * M_PI * (double)k * (double)j / (double)n;
        re += v[j] * cos(a); im += v[j] * sin(a);
    }
    return sqrt(re * re + im * im);
}

static void compute_features(const unsigned char *xb, double *F) {
    double v[D];
    for (int j = 0; j < D; j++) v[j] = (double)xb[j] / 255.0 * 8.0 - 4.0;
    double mean = 0.0;
    for (int j = 0; j < D; j++) mean += v[j];
    mean /= D;
    double var = 0.0;
    for (int j = 0; j < D; j++) var += (v[j] - mean) * (v[j] - mean);
    F[0] = mean;
    F[1] = sqrt(var / D);
    /* f2: max |v - moving average width 9, clamped edges| */
    double csum[D + 1]; csum[0] = 0.0;
    for (int j = 0; j < D; j++) csum[j + 1] = csum[j] + v[j];
    double f2 = 0.0;
    for (int j = 0; j < D; j++) {
        int a = j - 4 < 0 ? 0 : j - 4, b = j + 5 > D ? D : j + 5;
        double m = (csum[b] - csum[a]) / (double)(b - a);
        double r = fabs(v[j] - m);
        if (r > f2) f2 = r;
    }
    F[2] = f2;
    /* f3: max consecutive diff */
    double f3 = 0.0;
    for (int j = 1; j < D; j++) {
        double r = fabs(v[j] - v[j - 1]);
        if (r > f3) f3 = r;
    }
    F[3] = f3;
    /* f4: max split-mean difference */
    static const int cuts[5] = {16, 24, 32, 40, 48};
    double f4 = 0.0;
    for (int ci = 0; ci < 5; ci++) {
        int c = cuts[ci];
        double m1 = csum[c] / (double)c;
        double m2 = (csum[D] - csum[c]) / (double)(D - c);
        if (fabs(m1 - m2) > f4) f4 = fabs(m1 - m2);
    }
    F[4] = f4;
    /* f5: normalized half-DFT mismatch, k=1..10 */
    double f5 = 0.0;
    {
        double s1 = 0.0, s2 = 0.0, md[10];
        for (int k = 1; k <= 10; k++) {
            double m1 = dft_mag(v, 32, k), m2 = dft_mag(v + 32, 32, k);
            s1 += m1; s2 += m2;
            md[k - 1] = m1 - m2;
        }
        if (s1 > 0 && s2 > 0)
            for (int k = 0; k < 10; k++) {
                double r = fabs(md[k] / s1 - md[k] / s2) > 0 ? fabs((md[k] + 0) / s1 - 0) : 0;
                r = fabs(md[k] / s1 - md[k] / s2);
                if (r > f5) f5 = r;
            }
    }
    F[5] = f5;
    /* f6: high-frequency energy ratio, full window, k=1..12 */
    {
        double plo = 0.0, phi = 0.0;
        for (int k = 1; k <= 12; k++) {
            double p = dft_mag(v, D, k);
            p *= p;
            if (k >= 5) phi += p; else plo += p;
        }
        F[6] = (plo + phi) > 0 ? phi / (plo + phi) : 0.0;
    }
    /* f7: max second-difference (linear extrapolation residual) */
    double f7 = 0.0;
    for (int j = 2; j < D; j++) {
        double r = fabs(v[j] - 2.0 * v[j - 1] + v[j - 2]);
        if (r > f7) f7 = r;
    }
    F[7] = f7;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46454131) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], C = hd[2];
    if (nf != NF || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * nf + (long)(nf + 1) * C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + nf, *W = sd + nf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        compute_features(xi, F);
        int best = 0;
        double bestsc = 0.0;
        for (int c = 0; c < C; c++) {
            double s = 0.0;
            for (int j = 0; j < NF; j++) s += ((F[j] - (double)mu[j]) / (double)sd[j]) * (double)W[j * C + c];
            s += (double)W[NF * C + c];
            if (c == 0 || s > bestsc) { bestsc = s; best = c; }
        }
        unsigned char ob = (unsigned char)best;
        put_rec(stdout, &ob, 1);
    }
    return 0;
}
```