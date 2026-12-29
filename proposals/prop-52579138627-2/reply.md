```hypothesis
Family: label-resfeat — a fixed, hand-crafted time-domain/spectral feature extractor (spike score via median/MAD, max split-point mean shift, L1 distance between normalized first/second-half periodograms, max first difference, mean, sd) fed to a small L2 logistic model, with the decision threshold offset tuned on the last 20% of train and folded into the bias.
Why: the three injected anomaly types (spike, level shift, frequency change) each map to one nearly monotone feature, so a 6-feature linear model should separate them far better than 64 z-scored byte tables learned by label-linear, while infer cost (two 32-point DFTs + sorting 64 bytes) is much lower than 64x256 table lookups.
Falsification: if dev accuracy of this family is <= label-linear's on this task (or equal but not cheaper per item), the hand features do not capture the generators and the family should be dropped.
```

```python
"""label-resfeat: fixed anomaly features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Features (per 64-byte window): [max|x-med|/(1.4826*MAD+eps), max split mean shift / sd,
0.5*L1 between normalized half-periodograms, max|first diff| / sd, mean, sd].
Weights: int32 magic 0x52464C31, F, C, d; float32 W[F][C], b[C] (applied to raw features).
Threshold offset tuned on last 20% of train (file order), then model refit on all train."""
import json, struct, sys

import numpy as np

MAGIC, F, C = 0x52464C31, 6, 2
EPOCHS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64)
    n = x.shape[1]
    med = np.median(x, axis=1, keepdims=True)
    mad = np.median(np.abs(x - med), axis=1, keepdims=True)
    f1 = np.abs(x - med).max(1) / (1.4826 * mad[:, 0] + 1e-6)
    sd = x.std(1) + 1e-6
    cs = np.cumsum(x, axis=1)
    tot = cs[:, -1:]
    t = np.arange(1, n)
    left = cs[:, :-1] / t
    right = (tot - cs[:, :-1]) / (n - t)
    f2 = np.abs(left - right).max(1) / sd
    half = n // 2

    def spec(h):
        h = h - h.mean(1, keepdims=True)
        h = h / (h.std(1, keepdims=True) + 1e-6)
        k = np.arange(1, half // 2 + 1)
        ang = 2 * np.pi * np.outer(np.arange(half), k) / half
        P = (h @ np.cos(ang)) ** 2 + (h @ np.sin(ang)) ** 2
        return P / (P.sum(1, keepdims=True) + 1e-12)

    f3 = 0.5 * np.abs(spec(x[:, :half]) - spec(x[:, half:])).sum(1)
    f4 = np.abs(np.diff(x, axis=1)).max(1) / sd
    return np.stack([f1, f2, f3, f4, x.mean(1), sd], axis=1)


def fit(A, y, iters=EPOCHS):
    mu, sd = A.mean(0), A.std(0) + 1e-9
    Z = (A - mu) / sd
    Z = np.concatenate([Z, np.ones((len(Z), 1))], axis=1)
    Y = np.zeros((len(y), C)); Y[np.arange(len(y)), y] = 1.0
    W = np.zeros((F + 1, C))
    m = np.zeros_like(W); v = np.zeros_like(W)
    for t in range(1, iters + 1):
        S = Z @ W - S_MAX if False else Z @ W
        S = S - S.max(1, keepdims=True)
        P = np.exp(S); P /= P.sum(1, keepdims=True)
        G = (P - Y) / len(y)
        Gr = Z.T @ G
        Gr[:-1] += L2 * W[:-1]
        m = 0.9 * m + 0.1 * Gr
        v = 0.999 * v + 0.001 * Gr * Gr
        W -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, mu, sd


def acc(W, b1off, A, y):
    S = A @ W[:-1] + W[-1]
    S[:, 1] += b1off
    return (S.argmax(1) == y).mean()


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    A = feats(X)
    n = len(A); cut = n - n // 5  # last 20% = tuning split
    Wt, mu, sd = fit(A[:cut], y[:cut])
    At = (A[cut:] - mu) / sd
    best_c, best_a = 0.0, acc(Wt, 0.0, At, y[cut:])
    for c in np.arange(-4.0, 4.0001, 0.01):
        a = acc(Wt, float(c), At, y[cut:])
        if a > best_a:
            best_a, best_c = a, float(c)
    W, mu, sd = fit(A, y)
    Wr = W[:-1] / sd[:, None]
    b = W[-1] - (mu / sd) @ W[:-1]
    b[1] += best_c
    out = struct.pack("<4i", MAGIC, F, C, 64) + Wr.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resfeat: ./infer weights.bin in.rec N
 * Features per 64-byte window: spike (median/MAD), max split mean shift, half-spectrum L1,
 * max |first diff|, mean, sd. Linear scores; output class byte. Format: see train.py. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 6
#define D 64
#define HALF 32
#define NBIN 16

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

static int cmp_u8(const void *a, const void *b) {
    return (int)*(const unsigned char *)a - (int)*(const unsigned char *)b;
}

static void spectrum(const double *x, double *p) {
    double mu = 0.0;
    for (int i = 0; i < HALF; i++) mu += x[i];
    mu /= HALF;
    double var = 0.0;
    double d[HALF];
    for (int i = 0; i < HALF; i++) { d[i] = x[i] - mu; var += d[i] * d[i]; }
    double sd = sqrt(var / HALF) + 1e-6;
    double sum = 0.0;
    for (int k = 1; k <= NBIN; k++) {
        double re = 0.0, im = 0.0;
        for (int i = 0; i < HALF; i++) {
            double a = 2.0 * M_PI * k * i / HALF;
            re += d[i] * cos(a) / sd;
            im += d[i] * sin(a) / sd;
        }
        p[k - 1] = re * re + im * im;
        sum += p[k - 1];
    }
    for (int k = 0; k < NBIN; k++) p[k] /= sum + 1e-12;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x52464C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int f = hd[1], C = hd[2], d = hd[3];
    if (f != F || C != 2 || d != D || nw != 16 + 4L * (F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 4), *b = W + F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double fv[F], p1[NBIN], p2[NBIN];
    unsigned char s[D], dev[D];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *r = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double xx[D], mean = 0.0;
        for (int j = 0; j < D; j++) { s[j] = r[j]; xx[j] = r[j]; mean += xx[j]; }
        mean /= D;
        double var = 0.0;
        for (int j = 0; j < D; j++) var += (xx[j] - mean) * (xx[j] - mean);
        double sd = sqrt(var / D) + 1e-6;
        qsort(s, D, 1, cmp_u8);
        double med = (s[D / 2 - 1] + s[D / 2]) / 2.0;
        for (int j = 0; j < D; j++) dev[j] = (unsigned char)(fabs(xx[j] - med) > 255 ? 255 : fabs(xx[j] - med));
        qsort(dev, D, 1, cmp_u8);
        double mad = (dev[D / 2 - 1] + dev[D / 2]) / 2.0;
        double mx = 0.0;
        for (int j = 0; j < D; j++) { double e = fabs(xx[j] - med); if (e > mx) mx = e; }
        fv[0] = mx / (1.4826 * mad + 1e-6);
        double run = 0.0, shift = 0.0;
        for (int j = 0; j < D - 1; j++) {
            run += xx[j];
            double dl = fabs(run / (j + 1) - (var ? (mean * D - run) / (D - 1 - j) : 0.0));
            if (dl > shift) shift = dl;
        }
        fv[1] = shift / sd;
        spectrum(xx, p1); spectrum(xx + HALF, p2);
        double l1 = 0.0;
        for (int q = 0; q < NBIN; q++) l1 += fabs(p1[q] - p2[q]);
        fv[2] = 0.5 * l1;
        double md = 0.0;
        for (int j = 0; j < D - 1; j++) { double e = fabs(xx[j + 1] - xx[j]); if (e > md) md = e; }
        fv[3] = md / sd;
        fv[4] = mean; fv[5] = sd;
        double s0 = b[0], s1 = b[1];
        for (int j = 0; j < F; j++) { s0 += W[j * C + 0] * fv[j]; s1 += W[j * C + 1] * fv[j]; }
        unsigned char out = s1 > s0 ? 1 : 0;
        putchar(1); putchar(0); putchar(0); putchar(0); putchar(out);
    }
    return 0;
}
```