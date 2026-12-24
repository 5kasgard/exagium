```hypothesis
Family: label-dctshape — a "normalized spectral + shape-statistics" anomaly scorer, exported as a single
linear model over 38 engineered features, computed per window in both train.py (numpy) and infer.c (libc/libm only).

Why it should beat label-linear here: the three anomaly types (spike, level shift, frequency change) are hard for a
linear model on raw bytes because they are position- and phase-invariant, while the normal class is a noisy sinusoid
with arbitrary phase/amplitude. Per-window z-scoring removes phase/amplitude nuisance; then
 (a) the first 32 orthonormal DCT-II coefficients capture frequency changes (energy moves to other bins),
 (b) max/mean absolute first differences and max/min z-scores catch spikes,
 (c) first-vs-second-half mean/std differences catch level shifts.
A ridge IRLS logistic fit (closed-form Newton steps, deterministic, ~40 iters) on 4000x38 is instant, so training cost
is far below label-linear's 100-epoch Adam sweep; inference is ~2k multiply-adds per item (DCT) — comparable to or
cheaper than the table family.

Falsifier: if dev accuracy of this family is <= label-linear's dev accuracy on the same card, the hypothesis fails
(i.e., phase-invariant shape/spectral features do not separate these injected anomalies better than raw-byte tables).
```

```python
"""label-dctshape: per-window normalized spectral (DCT-II) + shape-statistics features, ridge IRLS logistic.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, single thread)
Features (38): 32 orthonormal DCT-II coefficients of the z-scored 64-sample window; max and mean absolute first
difference; second-half mean minus first-half mean; second-half std minus first-half std; max and min z-score.
Weights format: int32 magic 0x44435431, int32 nfeat, float32 mu[nfeat], sd[nfeat], w[nfeat], b (1 float).
Settings (fixed a priori, not tuned on dev/test): ridge lambda 1e-3, 40 Newton steps."""
import struct, sys

import numpy as np

NFEAT = 38
LAM = 1e-3
ITERS = 40
MAGIC = 0x44435431


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    """X: (n, 64) uint8 -> (n, 38) float64 features."""
    X = X.astype(np.float64)
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    n = X.shape[1]
    kk = np.arange(32)[:, None]
    nn = np.arange(n)[None, :]
    D = np.cos(np.pi / n * (nn + 0.5) * kk) * np.sqrt(2.0 / n)
    D[0] /= np.sqrt(2.0)              # orthonormal DCT-II
    dct = Z @ D.T                     # (n, 32)
    d1 = np.abs(np.diff(Z, axis=1))
    f_maxd = d1.max(axis=1)
    f_meand = d1.mean(axis=1)
    h = n // 2
    f_shift = Z[:, h:].mean(axis=1) - Z[:, :h].mean(axis=1)
    f_sds = Z[:, h:].std(axis=1) - Z[:, :h].std(axis=1)
    f_maxz = Z.max(axis=1)
    f_minz = Z.min(axis=1)
    return np.column_stack([dct, f_maxd, f_meand, f_shift, f_sds, f_maxz, f_minz])


def main():
    card = json_card = None
    import json
    json_card = json.load(open(sys.argv[1]))
    d = json_card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    # standardize features on training data (deterministic)
    fmu = F.mean(axis=0)
    fsd = F.std(axis=0)
    fsd[fsd == 0] = 1.0
    A = (F - fmu) / fsd
    n = A.shape[0]
    Xd = np.column_stack([A, np.ones(n)])          # last column = bias, unpenalized
    L = np.eye(NFEAT + 1) * LAM
    L[NFEAT, NFEAT] = 0.0
    w = np.zeros(NFEAT + 1)
    for _ in range(ITERS):
        s = Xd @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(s, -60.0, 60.0)))
        v = np.clip(p * (1.0 - p), 1e-6, None)
        grad = Xd.T @ (p - y) + L @ w
        H = (Xd.T * v) @ Xd + L
        step = np.linalg.solve(H, grad)
        w -= step
    fw, b = w[:NFEAT], float(w[NFEAT])
    out = struct.pack("<2i", MAGIC, NFEAT)
    out += fmu.astype("<f4").tobytes()
    out += fsd.astype("<f4").tobytes()
    out += fw.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-dctshape: ./infer weights.bin in.rec N
 * Reads weights (magic 0x44435431, nfeat, mu[nfeat], sd[nfeat], w[nfeat], b), computes the same 38 features per
 * 64-byte window as train.py (per-window z-score, 32 DCT-II coeffs, diff stats, half-window stats, max/min),
 * standardizes, scores w.f + b, and writes one output byte per record: 1 if score > 0 else 0. libc/libm only. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NFEAT 38
#define D 64
#define NDC 32
#define MAGIC 0x44435431

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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

static double g_cos[NDC][D];

static void init_cos(void) {
    for (int k = 0; k < NDC; k++)
        for (int n = 0; n < D; n++)
            g_cos[k][n] = cos(M_PI / (double)D * ((double)n + 0.5) * (double)k) * sqrt(2.0 / (double)D);
    for (int n = 0; n < D; n++) g_cos[0][n] /= sqrt(2.0);
}

static void window_features(const unsigned char *x, double *f) {
    double mu = 0.0;
    for (int i = 0; i < D; i++) mu += (double)x[i];
    mu /= (double)D;
    double sd = 0.0;
    for (int i = 0; i < D; i++) { double d0 = (double)x[i] - mu; sd += d0 * d0; }
    sd = sqrt(sd / (double)D);
    if (sd <= 0.0) sd = 1.0;
    double z[D];
    for (int i = 0; i < D; i++) z[i] = ((double)x[i] - mu) / sd;
    for (int k = 0; k < NDC; k++) {
        double s = 0.0;
        for (int i = 0; i < D; i++) s += z[i] * g_cos[k][i];
        f[k] = s;
    }
    int h = D / 2;
    double maxd = 0.0, sumd = 0.0;
    for (int i = 1; i < D; i++) {
        double a = fabs(z[i] - z[i - 1]);
        if (a > maxd) maxd = a;
        sumd += a;
    }
    f[NDC] = maxd;
    f[NDC + 1] = sumd / (double)(D - 1);
    double m1 = 0.0, m2 = 0.0, s1 = 0.0, s2 = 0.0;
    for (int i = 0; i < h; i++) m1 += z[i];
    m1 /= (double)h;
    for (int i = h; i < D; i++) m2 += z[i];
    m2 /= (double)(D - h);
    for (int i = 0; i < h; i++) { double d0 = z[i] - m1; s1 += d0 * d0; }
    s1 = sqrt(s1 / (double)h);
    for (int i = h; i < D; i++) { double d0 = z[i] - m2; s2 += d0 * d0; }
    s2 = sqrt(s2 / (double)(D - h));
    f[NDC + 2] = m2 - m1;
    f[NDC + 3] = s2 - s1;
    double mx = z[0], mn = z[0];
    for (int i = 1; i < D; i++) {
        if (z[i] > mx) mx = z[i];
        if (z[i] < mn) mn = z[i];
    }
    f[NDC + 4] = mx;
    f[NDC + 5] = mn;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (int32_t)wb[3] << 24;
    int32_t nf = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    if (magic != MAGIC || nf != NFEAT ||
        nw != 8 + 4L * (3L * NFEAT + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8);
    const float *sd = mu + NFEAT;
    const float *w = sd + NFEAT;
    float b;
    memcpy(&b, sd + 2L * NFEAT, sizeof(float));
    for (int i = 0; i < NFEAT; i++) if (!(sd[i] > 0.0f) || !isfinite((double)sd[i])) { fprintf(stderr, "bad weights\n"); return 3; }
    init_cos();
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NFEAT];
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        window_features(xi, f);
        double s = (double)b;
        for (int j = 0; j < NFEAT; j++)
            s += (double)w[j] * ((f[j] - (double)mu[j]) / (double)sd[j]);
        out1 = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out1, 1);
    }
    free(wb); free(x);
    return 0;
}
```