```hypothesis
Family: label-fourier-logit — a fixed deterministic feature extractor (window statistics + first 16 normalized DFT magnitudes of the de-meaned, unit-variance 64-sample window) feeding a balanced L2 logistic regression trained in numpy.
Why: anomalies here are spike (huge max-dev/kurtosis, flat broadband spectrum), level shift (half-mean difference), and frequency change (spectrum reshaping); handcrafted time/spectral features expose all three directly, unlike the label-linear table which must learn byte-value couplings from only ~380 positives. Cost per item is ~1k trig ops, likely below a 256-entry table lookup over 64 bytes × classes, and accuracy should clearly beat majority/label-linear.
Failure signature: if dev accuracy of the folded logistic on these features does not exceed label-linear's (or a tuned threshold sweep on the tuning split doesn't help), the features are not capturing the anomaly types and the family should be dropped.
```
```python
"""label-fourier-logit: deterministic window features + balanced L2 logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed fixed, single thread)
Features per 64-byte window: mean, log std, max |z|, kurtosis, max|d1|/sd, max|d2|/sd,
half-mean shift/sd, |median-mean|/sd, and |DFT| bins k=1..16 of the de-meaned window / (64*sd).
Weights file: int32 magic 0x31525446, int32 D, then float64 W[D] and bias B (features folded
out: standardization applied at train time). infer.c recomputes the features in double."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x31525446
D = 23  # 8 stats + 16 mags + mean + logsd  (kept explicit below)
SEED = 1
LR, L2, EPOCHS = 0.1, 1e-3, 2000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n, 64) float64 of raw byte values
    n, L = X.shape
    t = np.arange(L)
    m = X.mean(1)
    xc = X - m[:, None]
    s = X.std(1)
    s2 = np.where(s > 0, s, 1.0)
    z = xc / s2[:, None]
    maxdev = np.abs(z).max(1)
    kurt = (z ** 4).mean(1)
    d1 = np.abs(np.diff(X, axis=1)).max(1) / s2
    d2 = np.abs(np.diff(X, 2, axis=1)).max(1) / s2
    half = (X[:, L // 2:].mean(1) - X[:, :L // 2].mean(1)) / s2
    med = np.abs(np.median(X, axis=1) - m) / s2
    ang = -2.0 * math.pi / L * np.outer(np.arange(1, 17), t)  # (16, 64)
    mags = np.empty((n, 16))
    for k in range(16):
        c, sn = np.cos(ang[k]), np.sin(ang[k])
        mags[:, k] = np.abs(xc @ c + 1j * (xc @ sn)) / (L * s2)
    logsd = np.log1p(s)
    return np.column_stack([m, logsd, maxdev, kurt, d1, d2, half, med, mags])


def main():
    json.load(open(sys.argv[1]))  # card (read for contract; features are card-shape independent)
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = len(y)
    F = features(X)
    mu, sd = F.mean(0), F.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Fz = (F - mu) / sd
    posw = (n - y.sum()) / max(y.sum(), 1.0)
    w = np.zeros(F.shape[1])
    b = 0.0
    mw = np.zeros_like(w); vw = np.zeros_like(w); mb = vb = 0.0
    wt = np.where(y > 0, posw, 1.0) / n
    for t in range(1, EPOCHS + 1):
        p = 1.0 / (1.0 + np.exp(-(Fz @ w + b)))
        g = (p - y) * wt
        gw = Fz.T @ g + L2 * w
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (math.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    W = w / sd
    B = b - float((w * mu / sd).sum())
    out = struct.pack("<ii", MAGIC, len(W)) + W.astype("<f8").tobytes() + struct.pack("<d", B)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-fourier-logit: ./infer weights.bin in.rec N
 * Recomputes the train.py features in double, applies folded logistic weights, outputs one
 * byte (0/1) per record. Weights: int32 magic 0x31525446, int32 D, float64 W[D], float64 B. */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

#define L 64
#define KMAX 16

static double featurize(const unsigned char *xb, const double *W, int D) {
    double x[L], m = 0, s = 0;
    for (int i = 0; i < L; i++) { x[i] = xb[i]; m += x[i]; }
    m /= L;
    for (int i = 0; i < L; i++) s += (x[i] - m) * (x[i] - m);
    s = sqrt(s / L);
    if (s <= 0) s = 1.0;
    double maxdev = 0, kurt = 0, d1max = 0, d2max = 0;
    for (int i = 0; i < L; i++) {
        double z = (x[i] - m) / s, az = fabs(z);
        if (az > maxdev) maxdev = az;
        kurt += z * z * z * z;
    }
    kurt /= L;
    for (int i = 0; i + 1 < L; i++) {
        double d = fabs(x[i + 1] - x[i]) / s;
        if (d > d1max) d1max = d;
    }
    for (int i = 0; i + 2 < L; i++) {
        double d = fabs(x[i + 2] - 2 * x[i + 1] + x[i]) / s;
        if (d > d2max) d2max = d;
    }
    double h1 = 0, h2 = 0;
    for (int i = 0; i < L / 2; i++) { h1 += x[i]; h2 += x[L / 2 + i]; }
    double half = (h2 - h1) / (L / 2) / s;
    double tmp[L];
    memcpy(tmp, x, sizeof(tmp));
    qsort(tmp, L, sizeof(double), cmpd);
    double med = fabs(0.5 * (tmp[L / 2 - 1] + tmp[L / 2]) - m) / s;
    double dot = 0;
    /* feature order: mean, logsd, maxdev, kurt, d1, d2, half, med, mags[16] */
    double fv0 = m, fv1 = log1p(s);
    if (D > 0) dot += W[0] * fv0;
    if (D > 1) dot += W[1] * fv1;
    if (D > 2) dot += W[2] * maxdev;
    if (D > 3) dot += W[3] * kurt;
    if (D > 4) dot += W[4] * d1max;
    if (D > 5) dot += W[5] * d2max;
    if (D > 6) dot += W[6] * half;
    if (D > 7) dot += W[7] * med;
    for (int k = 1; k <= KMAX && 8 + k - 1 < D; k++) {
        double re = 0, im = 0;
        for (int t = 0; t < L; t++) {
            double a = -2.0 * M_PI / L * k * t;
            re += x[t] * cos(a) - m * cos(a);
            im += x[t] * sin(a) - m * sin(a);
        }
        dot += W[8 + k - 1] * sqrt(re * re + im * im) / (L * s);
    }
    return dot;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (int32_t)wb[3] << 24;
    int32_t D = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    if (magic != 0x31525446 || D < 1 || D > 256 || nw != 8 + 8L * D + 8) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    double W[256], B;
    memcpy(W, wb + 8, sizeof(double) * D);
    memcpy(&B, wb + 8 + 8L * D, sizeof(double));
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }
        double dot = featurize(xi, W, D) + B;
        unsigned char out = dot >= 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```