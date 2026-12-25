```hypothesis
Family: label-resid (hand-crafted residual/spectral features + logistic head). Each 64-sample window is
decoded to floats and reduced to 12 features that directly match the three injected anomaly types:
max |first|/|second| difference (spikes), half-window means and stds (level shifts), and split-window
15-bin periodogram peaks with cross-half magnitude ratios (frequency changes). A deterministic
full-batch logistic regression (no RNG at all) is trained on these features. The table/linear family
must learn these detectors from raw bytes through a 256-entry-per-byte lookup, wasting capacity; here
the invariances are built in, so I expect higher dev accuracy (ideally >97% vs majority floor 89.5%)
at similar or lower per-item cost (two 32-point DFTs). If dev accuracy does not beat label-linear,
the features mismatch the generator and the family fails.
```

```python
"""label-resid: hand-crafted residual/spectral features + deterministic logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin   (stdlib + numpy, no RNG, single thread)
Features per 64-byte window (decoded x = b*8/255 - 4):
 0 mean(x[0:32])            1 mean(x[32:64])
 2 max|first difference|    3 max|second difference|
 4 std(x)                   5 std(first difference)
 6 peak DFT bin (k=1..15) of first half   7 peak bin of second half
 8 |peak1-peak2|            9 peak magnitude, second half
10 magnitude of half2 at half1's peak / peak magnitude of half2
11 peak magnitude, first half
Logistic regression: full-batch Adam, fixed 4000 steps, L2 1e-3 (deterministic).
Weights format: int32 magic 0x52454931, int32 K=12, float32 mu[K], sd[K], w[K], bias."""
import json, struct, sys

import numpy as np

MAGIC = 0x52454931
K = 12
STEPS, LR, L2 = 4000, 0.05, 1e-3
HALF = 32
NKS = 15


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def peak_mags(H):
    """H: (n, HALF) float64 -> (n, NKS) DFT magnitudes for k=1..NKS."""
    t = np.arange(HALF, dtype=np.float64)
    ang = 2.0 * np.pi * np.outer(np.arange(1, NKS + 1, dtype=np.float64), t) / HALF
    C, S = np.cos(ang), np.sin(ang)
    return np.hypot(H @ C.T, H @ S.T)


def features(Xb):
    Xb = np.asarray(Xb, dtype=np.uint8)
    X = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = X.shape[0]
    F = np.empty((n, K), dtype=np.float64)
    d1 = np.diff(X, axis=1)
    d2 = np.diff(X, 2, axis=1)
    F[:, 0] = X[:, :HALF].mean(axis=1)
    F[:, 1] = X[:, HALF:].mean(axis=1)
    F[:, 2] = np.abs(d1).max(axis=1)
    F[:, 3] = np.abs(d2).max(axis=1)
    F[:, 4] = X.std(axis=1)
    F[:, 5] = d1.std(axis=1)
    m1 = peak_mags(X[:, :HALF])
    m2 = peak_mags(X[:, HALF:])
    p1 = m1.argmax(axis=1)
    p2 = m2.argmax(axis=1)
    F[:, 6] = p1
    F[:, 7] = p2
    F[:, 8] = np.abs(p1 - p2)
    F[:, 9] = m2[np.arange(n), p2]
    F[:, 10] = m2[np.arange(n), p1] / (F[:, 9] + 1e-9)
    F[:, 11] = m1[np.arange(n), p1]
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(Xb)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = (F - mu) / sd
    n = Z.shape[0]
    w = np.zeros(K, dtype=np.float64)
    b = 0.0
    m = np.zeros(K); v = np.zeros(K); mb = 0.0; vb = 0.0
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = p - y
        gw = Z.T @ g / n + L2 * w
        gb = g.sum() / n
        m = 0.9 * m + 0.1 * gw
        v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<ii", MAGIC, K)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N
 * Reads weights.bin (magic 0x52454931, K, mu[K], sd[K], w[K], bias), computes the same 12
 * hand-crafted features as train.py on each 64-byte window, standardizes, and writes one byte
 * per item: 1 if logit >= 0 else 0. libc/libm only, C11. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HALF 32
#define NKS 15
#define D 64

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? (size_t)*n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
    if (fread(b, 1, (size_t)*n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static double COS[NKS][HALF], SIN[NKS][HALF];

static void init_tables(void) {
    for (int k = 0; k < NKS; k++)
        for (int i = 0; i < HALF; i++) {
            double a = 2.0 * M_PI * (double)(k + 1) * (double)i / (double)HALF;
            COS[k][i] = cos(a);
            SIN[k][i] = sin(a);
        }
}

static void peak_mags(const double *x, double *mags) {
    for (int k = 0; k < NKS; k++) {
        double re = 0.0, im = 0.0;
        for (int i = 0; i < HALF; i++) {
            re += x[i] * COS[k][i];
            im += x[i] * SIN[k][i];
        }
        mags[k] = sqrt(re * re + im * im);
    }
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {(unsigned char)(k & 255), (unsigned char)(k >> 8 & 255),
                          (unsigned char)(k >> 16 & 255), (unsigned char)(k >> 24)};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long N = atol(argv[3]);
    long nw;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t magic, K;
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&magic, wb, 4);
    memcpy(&K, wb + 4, 4);
    if (magic != 0x52454931 || K != 12 || nw != 8L + 12L * K + 4L) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 8);
    const float *sd = mu + K;
    const float *w  = sd + K;
    float biasf;
    memcpy(&biasf, wb + 8 + 12L * K, 4);
    double bias = (double)biasf;

    long nx = 0, pos = 0;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    init_tables();
    double F[12], m1[NKS], m2[NKS], hx[HALF];

    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = (uint32_t)x[pos] | (uint32_t)x[pos + 1] << 8 |
                     (uint32_t)x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if (k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        const unsigned char *r = x + pos + 4;
        pos += 4 + k;

        double d1max = 0.0, d2max = 0.0;
        double s1 = 0.0, s2 = 0.0, sum = 0.0, sumsq = 0.0, dsum = 0.0, dsumsq = 0.0, nd = 0.0;
        double prev1 = 0.0, prev2 = 0.0;
        for (int j = 0; j < D; j++) {
            double v = (double)r[j] * (8.0 / 255.0) - 4.0;
            if (j < HALF) { hx[j] = v; s1 += v; }
            else s2 += v;
            sum += v; sumsq += v * v;
            if (j >= 1) {
                double dd = v - prev1;
                if (fabs(dd) > d1max) d1max = fabs(dd);
                dsum += dd; dsumsq += dd * dd; nd += 1.0;
                if (j >= 2) {
                    double d2v = v - 2.0 * prev1 + prev2;
                    if (fabs(d2v) > d2max) d2max = fabs(d2v);
                }
            }
            prev2 = prev1; prev1 = v;
        }
        double mean = sum / (double)D;
        double var = sumsq / (double)D - mean * mean;
        double dmean = dsum / nd;
        double dvar = dsumsq / nd - dmean * dmean;

        peak_mags(hx, m1);
        peak_mags(hx + 0, m2); /* placeholder replaced below */
        /* second half */
        for (int j = 0; j < HALF; j++) hx[j] = (double)r[HALF + j] * (8.0 / 255.0) - 4.0;
        peak_mags(hx, m2);

        int p1 = 0, p2 = 0;
        for (int t = 1; t < NKS; t++) {
            if (m1[t] > m1[p1]) p1 = t;
            if (m2[t] > m2[p2]) p2 = t;
        }
        F[0] = s1 / (double)HALF;
        F[1] = s2 / (double)HALF;
        F[2] = d1max;
        F[3] = d2max;
        F[4] = sqrt(var > 0.0 ? var : 0.0);
        F[5] = sqrt(dvar > 0.0 ? dvar : 0.0);
        F[6] = (double)p1;
        F[7] = (double)p2;
        F[8] = (double)(p1 > p2 ? p1 - p2 : p2 - p1);
        F[9] = m2[p2];
        F[10] = m2[p1] / (m2[p2] + 1e-9);
        F[11] = m1[p1];

        double z = bias;
        for (int c = 0; c < K; c++)
            z += (double)w[c] * ((F[c] - (double)mu[c]) / (double)sd[c]);
        unsigned char out = z >= 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```