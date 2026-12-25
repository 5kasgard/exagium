```hypothesis
Family: label-sigfeat — hand-crafted signal features (robust spike/level-shift statistics + small DFT
magnitudes over the full window and both halves) fed to a plain L2 logistic regression.
Why: the anomalies are physically structured (±8sd spike, +6sd level shift, frequency change), so a few
interpretable features isolate each mechanism directly; label-linear must instead learn sinusoid structure
byte-by-byte from only ~360 positives. The half-window DFT pair specifically catches frequency changes,
max|diff|/max|x-med| catch spikes and level shifts. Risk: if dev accuracy is not clearly above label-linear's
(or if threshold tuning on the split's last 20% doesn't transfer), the features are missing the mechanisms
and the family fails. Fully deterministic (no RNG), trivially cheap at inference (~64 sin/cos pairs per item).
```

```python
"""label-sigfeat: hand-crafted signal features + L2 logistic regression for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features (per 64-byte window, dequantized to floats): mean, std, robust spike score, max/mean first
difference, max second difference, best split level shift, DFT magnitudes k=1..8 (full window, first
half, second half), |argmax freq difference between halves|, half-magnitude ratio. Decision threshold is
tuned on the tuning split (last 20% of train.in, file order), then the model is refit on all of train.
Weights format: int32 magic 0x53414631, F, d; float32 w[F] (pre-standardized), b, thr."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x53414631
NK = 8                      # DFT frequencies 1..8
LR, ITERS, L2 = 0.05, 4000, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(V):
    n, d = V.shape
    F = 7 + 3 * NK + 2
    out = np.zeros((n, F))
    med = np.median(V, axis=1)
    mad = np.median(np.abs(V - med[:, None]), axis=1)
    std = V.std(axis=1)
    sigma = np.where(mad > 1e-9, 1.4826 * mad, std)
    sigma = np.where(sigma > 1e-9, sigma, 1.0)
    stdg = np.where(std > 1e-9, std, 1.0)
    out[:, 0] = V.mean(axis=1)
    out[:, 1] = std
    out[:, 2] = np.abs(V - med[:, None]).max(axis=1) / sigma
    d1 = np.diff(V, axis=1)
    d2 = np.diff(V, 2, axis=1)
    out[:, 3] = np.abs(d1).max(axis=1) / sigma
    out[:, 4] = np.abs(d1).mean(axis=1) / sigma
    out[:, 5] = np.abs(d2).max(axis=1) / sigma
    sh = np.zeros(n)
    for s in (d // 4, d // 2, 3 * d // 4):
        sh = np.maximum(sh, np.abs(V[:, :s].mean(axis=1) - V[:, s:].mean(axis=1)) / sigma)
    out[:, 6] = sh
    ks = np.arange(1, NK + 1)
    ang = 2 * math.pi * ks[None, :] * np.arange(d)[:, None] / d
    cosF, sinF = np.cos(ang), np.sin(ang)
    mfull = np.sqrt((V @ cosF) ** 2 + (V @ sinF) ** 2) / (d / 2.0) / stdg[:, None]
    L = d // 2
    ang2 = 2 * math.pi * ks[None, :] * np.arange(L)[:, None] / L
    cosH, sinH = np.cos(ang2), np.sin(ang2)
    m1 = np.sqrt((V[:, :L] @ cosH) ** 2 + (V[:, :L] @ sinH) ** 2) / (L / 2.0) / stdg[:, None]
    m2 = np.sqrt((V[:, L:] @ cosH) ** 2 + (V[:, L:] @ sinH) ** 2) / (L / 2.0) / stdg[:, None]
    out[:, 7:7 + NK] = mfull
    out[:, 7 + NK:7 + 2 * NK] = m1
    out[:, 7 + 2 * NK:7 + 3 * NK] = m2
    out[:, 7 + 3 * NK] = np.abs(m1.argmax(axis=1) - m2.argmax(axis=1)).astype(float)
    out[:, 8 + 3 * NK] = m2.max(axis=1) / (m1.max(axis=1) + 1e-9)
    return out


def fit(Zs, y, n_feat):
    w = np.zeros(n_feat); b = 0.0
    m = np.zeros(n_feat); v = np.zeros(n_feat); mb = vb = 0.0
    n = len(y)
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Zs @ w + b)))
        gw = Zs.T @ (p - y) / n + L2 * w
        gb = (p - y).mean()
        m = 0.9 * m + 0.1 * gw; v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    recs = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d)
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    F = feats(V[:1]).shape[1]
    Z = feats(V)

    # tuning split: last 20% of train.in, file order
    n = len(y); nt = n - n // 5
    Ztr, ytr, Ztu, ytu = Z[:nt], y[:nt], Z[nt:], y[nt:]
    mu = Ztr.mean(axis=0); sd = Ztr.std(axis=0); sd = np.where(sd > 1e-9, sd, 1.0)
    wA, bA = fit((Ztr - mu) / sd, ytr, F)
    scores = (Ztu - mu) / sd @ wA + bA
    p = 1.0 / (1.0 + np.exp(-scores))
    grid = np.arange(0.05, 0.96, 0.01)
    accs = [((p >= t).astype(np.int64) == ytu.astype(np.int64)).mean() for t in grid]
    thr = float(grid[int(np.argmax(accs))])

    # final fit on all of train
    mu = Z.mean(axis=0); sd = Z.std(axis=0); sd = np.where(sd > 1e-9, sd, 1.0)
    w, b = fit((Z - mu) / sd, y, F)
    w2 = (w / sd).astype(np.float32)
    b2 = float(b - np.sum(w * mu / sd))
    out = struct.pack("<3i", MAGIC, F, d) + w2.astype("<f4").tobytes() + struct.pack("<2f", b2, thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfeat: ./infer weights.bin in.rec N
 * Recomputes the hand-crafted signal features per record and applies a pre-standardized linear
 * model with a tuned threshold. Output: one byte per record, the class (1 = anomaly).
 * Format: int32 magic 0x53414631, F, d; float32 w[F], b, thr. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NK 8
#define PI 3.14159265358979323846

static int F feat_count(void) { return 7 + 3 * NK + 2; }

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

static double median(double *a, int n) { /* sorts a in place */
    qsort(a, n, sizeof(double), cmpd);
    return n % 2 ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static void features(const unsigned char *rec, int d, double *f) {
    double *x = malloc(sizeof(double) * d);
    double *tmp = malloc(sizeof(double) * d);
    for (int i = 0; i < d; i++) x[i] = rec[i] * (8.0 / 255.0) - 4.0;
    double mean = 0.0;
    for (int i = 0; i < d; i++) mean += x[i];
    mean /= d;
    double var = 0.0;
    for (int i = 0; i < d; i++) var += (x[i] - mean) * (x[i] - mean);
    double std = sqrt(var / d);
    for (int i = 0; i < d; i++) tmp[i] = x[i];
    double med = median(tmp, d);
    for (int i = 0; i < d; i++) tmp[i] = fabs(x[i] - med);
    double mad = median(tmp, d);
    double sigma = mad > 1e-9 ? 1.4826 * mad : std;
    if (sigma <= 1e-9) sigma = 1.0;
    if (std <= 1e-9) std = 1.0;
    f[0] = mean; f[1] = std;
    double mx = 0.0;
    for (int i = 0; i < d; i++) { double a = fabs(x[i] - med); if (a > mx) mx = a; }
    f[2] = mx / sigma;
    double mxd1 = 0.0, sd1 = 0.0, mxd2 = 0.0;
    for (int i = 0; i + 1 < d; i++) {
        double a = fabs(x[i + 1] - x[i]);
        if (a > mxd1) mxd1 = a; sd1 += a;
        if (i + 2 < d) { double b = fabs(x[i + 2] - 2 * x[i + 1] + x[i]); if (b > mxd2) mxd2 = b; }
    }
    f[3] = mxd1 / sigma;
    f[4] = sd1 / (d - 1) / sigma;
    f[5] = mxd2 / sigma;
    double sh = 0.0;
    int splits[3] = {d / 4, d / 2, 3 * d / 4};
    for (int s = 0; s < 3; s++) {
        int q = splits[s]; double m1 = 0, m2 = 0;
        for (int i = 0; i < q; i++) m1 += x[i];
        for (int i = q; i < d; i++) m2 += x[i];
        m1 /= q; m2 /= (d - q);
        double a = fabs(m1 - m2) / sigma;
        if (a > sh) sh = a;
    }
    f[6] = sh;
    /* DFT magnitudes, k = 1..NK */
    double mmax1 = 0, mmax2 = 0;
    int am1 = 0, am2 = 0;
    for (int kk = 1; kk <= NK; kk++) {
        double re = 0, im = 0;
        for (int i = 0; i < d; i++) {
            double a = 2 * PI * kk * i / d;
            re += x[i] * cos(a); im += x[i] * sin(a);
        }
        f[6 + kk] = sqrt(re * re + im * im) / (d / 2.0) / std;
    }
    int L = d / 2;
    for (int h = 0; h < 2; h++) {
        for (int kk = 1; kk <= NK; kk++) {
            double re = 0, im = 0;
            for (int i = 0; i < L; i++) {
                double a = 2 * PI * kk * i / L;
                double v = x[h * L + i];
                re += v * cos(a); im += v * sin(a);
            }
            double m = sqrt(re * re + im * im) / (L / 2.0) / std;
            f[6 + NK + h * NK + kk] = m;
            if (h == 0) { if (m > mmax1 || kk == 1) { if (m > mmax1 || kk == 1) { mmax1 = m; am1 = kk - 1; } } }
            else       { if (m > mmax2 || kk == 1) { mmax2 = m; am2 = kk - 1; } }
        }
    }
    f[7 + 3 * NK] = am1 > am2 ? am1 - am2 : am2 - am1;
    f[8 + 3 * NK] = mmax2 / (mmax1 + 1e-9);
    free(x); free(tmp);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t magic, Fh, d;
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&magic, wb, 4); memcpy(&Fh, wb + 4, 4); memcpy(&d, wb + 8, 4);
    int F = 7 + 3 * NK + 2;
    if (magic != 0x53414631 || Fh != F || d < 16 || d % 2 != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    if (nw != 12L + 4L * F + 8) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *w = (const float *)(wb + 12);
    float b, thr;
    memcpy(&b, wb + 12 + 4L * F, 4);
    memcpy(&thr, wb + 12 + 4L * F + 4, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * F);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, f);
        double z = b;
        for (int j = 0; j < F; j++) z += w[j] * f[j];
        double p = 1.0 / (1.0 + exp(-z));
        unsigned char out = p >= (double)thr ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```