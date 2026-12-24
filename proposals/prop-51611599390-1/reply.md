```hypothesis
Family: "feat-linear" — a feature-engineered linear model, distinct from label-linear (raw byte tables), gbdt, knn, etc.
Idea: the three anomaly types have crisp statistical signatures that a linear model on raw bytes only sees weakly:
spikes -> max |x - 7-tap centered moving-average residual|; level shifts -> mean(last 32) - mean(first 32) and std
difference; frequency changes -> normalized rFFT magnitude shape (31 sqrt-normalized bins) plus the L1 distance
between normalized spectra of the first and second halves. Concatenate raw z-scored bytes with these ~37 derived
stats (101 features total), standardize, and fit a class-weighted logistic regression (full-batch Adam, deterministic).
L2 and the decision threshold are tuned on the last 20% of train.in only, then the model is refit on all of train and
the threshold folded into the bias. Inference is one dot product after O(d^2) feature computation with precomputed
cos/sin tables. Result that would falsify: dev accuracy at or below label-linear's (or below the 0.895 majority floor),
which would mean the hand features add nothing over raw bytes here.
```

```python
"""feat-linear: statistical-feature logistic regression for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features (101): 64 raw byte values + max|first difference| + std(first difference) +
max|x - centered moving-average(<=7)| + 31 sqrt-normalized rFFT magnitudes (bins 1..31, mean removed,
scale-invariant) + L1 distance between normalized 32-point half-spectra + mean(second half) - mean(first half) +
std(second half) - std(first half). Class-weighted logistic regression, full-batch Adam.
L2 and decision threshold tuned on the last 20% of train (file order); final model refit on all train.
Weights: int32 magic 0x46545231, int32 D; float32 mu[D], sd[D], w[D], b. Predict 1 iff z >= 0 with z = w.x' + b."""
import json, struct, sys

import numpy as np

MAGIC = 0x46545231
L2S = (1e-5, 1e-4, 1e-3)
EPOCHS, LR = 500, 0.05


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    Xf = X.astype(np.float64)
    n, d = Xf.shape
    feats = [Xf]
    g = np.diff(Xf, axis=1)
    feats.append(np.abs(g).max(1, keepdims=True))
    feats.append(g.std(1, keepdims=True))
    c = np.cumsum(np.concatenate([np.zeros((n, 1)), Xf], axis=1), axis=1)
    res = np.empty_like(Xf)
    for i in range(d):
        a, b = max(0, i - 3), min(d, i + 4)
        res[:, i] = Xf[:, i] - (c[:, b] - c[:, a]) / (b - a)
    feats.append(np.abs(res).max(1, keepdims=True))
    Xc = Xf - Xf.mean(1, keepdims=True)
    mag = np.abs(np.fft.rfft(Xc, axis=1)[:, 1:32])
    mag /= mag.sum(1, keepdims=True) + 1e-9
    feats.append(np.sqrt(mag))
    A = np.fft.rfft(Xf[:, :32] - Xf[:, :32].mean(1, keepdims=True), axis=1)[:, 1:17]
    B = np.fft.rfft(Xf[:, 32:] - Xf[:, 32:].mean(1, keepdims=True), axis=1)[:, 1:17]
    ma = np.abs(A); ma /= ma.sum(1, keepdims=True) + 1e-9
    mb = np.abs(B); mb /= mb.sum(1, keepdims=True) + 1e-9
    feats.append(np.sqrt(np.abs(ma - mb)).sum(1, keepdims=True))
    feats.append(Xf[:, 32:].mean(1, keepdims=True) - Xf[:, :32].mean(1, keepdims=True))
    feats.append(Xf[:, 32:].std(1, keepdims=True) - Xf[:, :32].std(1, keepdims=True))
    return np.concatenate(feats, axis=1)


def fit(Xf, y, l2):
    n, d = Xf.shape
    mu = Xf.mean(0)
    sd = np.maximum(Xf.std(0), 1e-6)
    Z = (Xf - mu) / sd
    pos = max(float(y.sum()), 1.0)
    neg = max(float(n - y.sum()), 1.0)
    cw = np.where(y == 1, n / (2.0 * pos), n / (2.0 * neg))
    w = np.zeros(d); b = 0.0
    mw = np.zeros(d); vw = np.zeros(d); mbo = vbo = 0.0
    for t in range(1, EPOCHS + 1):
        z = np.clip(Z @ w + b, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        g = (p - y) * cw
        gw = Z.T @ g / n + l2 * w
        gb = g.mean()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mbo = 0.9 * mbo + 0.1 * gb; vbo = 0.999 * vbo + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mbo / (1 - 0.9 ** t)) / (np.sqrt(vbo / (1 - 0.999 ** t)) + 1e-8)
    return mu, sd, w, b


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    n = len(y)
    split = n - n // 5  # tune on last 20% in file order
    best = None
    for l2 in L2S:
        mu, sd, w, b = fit(F[:split], y[:split], l2)
        s = ((F[split:] - mu) / sd) @ w + b
        for t in np.unique(s):
            acc = float(((s >= t).astype(np.float64) == y[split:]).mean())
            if best is None or acc > best[0] + 1e-12:
                best = (acc, l2, float(t))
    _, l2, thr = best
    mu, sd, w, b = fit(F, y, l2)
    b -= thr
    out = struct.pack("<2i", MAGIC, F.shape[1])
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + np.array([b], "<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-linear infer: ./infer weights.bin in.rec N
 * Recomputes the statistical features of train.py in double precision, then one linear score.
 * Weights: int32 magic 0x46545231, int32 D; float32 mu[D], sd[D], w[D], b. Output: 1 byte per item, class >= 0 ? 1 : 0. */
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

#define D 101
#define HALF 16

static double ctab[31][64], stab[31][64], hct[HALF][32], hst[HALF][32];

static void tables(void) {
    for (int k = 1; k <= 31; k++)
        for (int i = 0; i < 64; i++) {
            double a = 2.0 * M_PI * k * i / 64.0;
            ctab[k - 1][i] = cos(a); stab[k - 1][i] = sin(a);
        }
    for (int k = 1; k <= HALF; k++)
        for (int i = 0; i < 32; i++) {
            double a = 2.0 * M_PI * k * i / 32.0;
            hct[k - 1][i] = cos(a); hst[k - 1][i] = sin(a);
        }
}

/* dft magnitudes bins 1..nb of x[0..n), mean removed; returns magnitudes via out[] (nb values) */
static void spec(const double *x, int n, const double (*ct)[32], const double (*st)[32], int nb, double *out) {
    double mean = 0.0;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= n;
    for (int k = 0; k < nb; k++) {
        double re = 0.0, im = 0.0;
        for (int i = 0; i < n; i++) {
            double v = x[i] - mean;
            re += v * ct[k][i]; im -= v * st[k][i];
        }
        out[k] = sqrt(re * re + im * im);
    }
}

static double feat[D];

static void compute(const unsigned char *xb) {
    double x[64];
    for (int i = 0; i < 64; i++) x[i] = (double)xb[i];
    for (int i = 0; i < 64; i++) feat[i] = x[i];
    double gmax = 0.0, gs = 0.0, gsq = 0.0;
    for (int i = 0; i < 63; i++) {
        double g = x[i + 1] - x[i], a = fabs(g);
        if (a > gmax) gmax = a;
        gs += g; gsq += g * g;
    }
    gs /= 63.0;
    feat[64] = gmax;
    feat[65] = sqrt(gsq / 63.0 - gs * gs);
    double cs = 0.0, rmax = 0.0;
    for (int i = 0; i < 64; i++) cs += x[i];
    for (int i = 0; i < 64; i++) {
        int a = i - 3 < 0 ? 0 : i - 3, b = i + 4 > 64 ? 64 : i + 4;
        double m = 0.0;
        for (int j = a; j < b; j++) m += x[j];
        m /= (b - a);
        double r = fabs(x[i] - m);
        if (r > rmax) rmax = r;
    }
    (void)cs;
    feat[66] = rmax;
    double mag[31], ma[HALF], mb[HALF], xa[32];
    double tot = 0.0;
    spec(x, 64, ctab, stab, 31, mag);
    for (int k = 0; k < 31; k++) tot += mag[k];
    for (int k = 0; k < 31; k++) feat[67 + k] = sqrt(mag[k] / (tot + 1e-9));
    for (int i = 0; i < 32; i++) xa[i] = x[i];
    spec(xa, 32, hct, hst, HALF, ma);
    for (int i = 0; i < 32; i++) xa[i] = x[32 + i];
    spec(xa, 32, hct, hst, HALF, mb);
    double ta = 0.0, tb = 0.0;
    for (int k = 0; k < HALF; k++) { ta += ma[k]; tb += mb[k]; }
    double dist = 0.0;
    for (int k = 0; k < HALF; k++) {
        double a = ma[k] / (ta + 1e-9), b = mb[k] / (tb + 1e-9);
        dist += sqrt(fabs(a - b));
    }
    feat[98] = dist;
    double m1 = 0.0, m2 = 0.0, s1 = 0.0, s2 = 0.0;
    for (int i = 0; i < 32; i++) { m1 += x[i]; m2 += x[32 + i]; }
    m1 /= 32.0; m2 /= 32.0;
    for (int i = 0; i < 32; i++) { s1 += (x[i] - m1) * (x[i] - m1); s2 += (x[32 + i] - m2) * (x[32 + i] - m2); }
    s1 = sqrt(s1 / 32.0); s2 = sqrt(s2 / 32.0);
    feat[99] = m2 - m1;
    feat[100] = s2 - s1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    tables();
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t magic, d;
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4);
    if (magic != 0x46545231 || d != D || nw != 8L + 4L * (3L * d + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + d, *w = sd + d;
    float bf; memcpy(&bf, w + d, 4);
    double b = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute(xi);
        double z = b;
        for (int j = 0; j < D; j++) z += (double)w[j] * (feat[j] - (double)mu[j]) / (double)sd[j];
        unsigned char cls = z >= 0.0 ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```