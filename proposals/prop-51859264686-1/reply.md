```hypothesis
Family: label-featlog — hand-crafted signal-statistics features (robust outlier score, split-mean
level-shift score, first/second-difference energy, first 8 DFT magnitudes and a spectral-ratio)
feeding a standardized multinomial logistic head.
Why: the three anomaly types (spike, level shift, frequency change) each have a nearly sufficient
one-dimensional statistic (max |x - median|, max split-mean gap, high-frequency energy / bin ratio),
so a linear model on those features should separate the classes far better than a linear model on
raw byte tables, while using ~16 floats per item — cheaper at inference than the 64x256 table walk.
Failure evidence: if dev accuracy of featlog is at or below label-linear's (i.e. features do not
capture the injected anomalies better than per-byte tables), the hypothesis is wrong.
Cost: ~1-2k flops + one 64-element median sort per item; weights file is a few hundred bytes.
```

```python
"""label-featlog: signal-statistics features + multinomial logistic head for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features per 64-byte window x (decoded x = b/255*8 - 4):
  f0 mean, f1 std, f2 max|x-median|/(std+eps) [spike], f3 max split-mean gap [level shift],
  f4 max |first diff|, f5 std of first diffs, f6 log mean squared second diff [roughness],
  f7..f14 log DFT magnitudes k=1..8, f15 log (m2+m3)/(m1+eps) [frequency change].
All non-signed features log1p-transformed, then z-scored with stored mu/sd.
Weights: int32 magic 0x53464531, int32 F, C; float32 mu[F], sd[F], W[C][F], b[C]."""
import json, struct, sys

import numpy as np

F_FEATS = 16
ITERS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n, 64) uint8 -> float features (n, F_FEATS)
    x = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, d = x.shape
    xs = np.sort(x, axis=1)
    med = 0.5 * (xs[:, d // 2 - 1] + xs[:, d // 2])
    mu = x.mean(axis=1)
    sd = x.std(axis=1)
    dev = np.abs(x - med[:, None]).max(axis=1) / (sd + 1e-6)

    csum = np.cumsum(x, axis=1)
    tot = csum[:, -1:]
    ks = np.arange(6, 59)
    left = csum[:, ks - 1] / ks
    right = (tot - csum[:, ks - 1]) / (d - ks)
    split = np.abs(left - right).max(axis=1)

    df = np.diff(x, axis=1)
    d2 = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
    f_maxdiff = np.abs(df).max(axis=1)
    f_dstd = df.std(axis=1)
    f_rough = np.log1p((d2 * d2).mean(axis=1))

    t = np.arange(d)
    mags = []
    for kk in range(1, 9):
        c = np.cos(2.0 * np.pi * kk * t / d)
        s = np.sin(2.0 * np.pi * kk * t / d)
        mags.append(np.abs((x - mu[:, None]) @ c + 1j * ((x - mu[:, None]) @ s)) / d)
    mags = np.stack(mags, axis=1)
    ratio = (mags[:, 1] + mags[:, 2]) / (mags[:, 0] + 1e-6)

    Z = np.stack([
        mu, sd,
        np.log1p(np.clip(dev, 0, None)),
        np.log1p(np.clip(split, 0, None)),
        np.log1p(np.clip(f_maxdiff, 0, None)),
        np.log1p(np.clip(f_dstd, 0, None)),
        f_rough,
    ] + [np.log1p(mags[:, i]) for i in range(8)] + [np.log1p(np.clip(ratio, 0, None))], axis=1)
    return Z


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    Z = features(X)
    F = Z.shape[1]
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Zs = (Z - mu) / sd

    W = np.zeros((F, C))
    b = np.zeros(C)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, ITERS + 1):
        S = Zs @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Zs.T @ G + L2 * W
        gb = G.sum(axis=0)
        for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", 0x53464531, F, C, d)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W.T.astype("<f8").tobytes() + b.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog: ./infer weights.bin in.rec N
 * Features (must match train.py exactly) from each d-byte window, z-scored, argmax over C linear scores.
 * Weights: int32 magic 0x53464531, F, C, d; float64 mu[F], sd[F], W[C][F], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 4096
#define MAXF 64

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

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double xs[MAXD], work[MAXD];
static double feat[MAXF];

static void compute_features(const unsigned char *xb, int d, int F) {
    if (d < 4 || d > MAXD) { fprintf(stderr, "bad record length\n"); exit(3); }
    for (int i = 0; i < d; i++) xs[i] = (double)xb[i] / 255.0 * 8.0 - 4.0;
    double mu = 0.0;
    for (int i = 0; i < d; i++) mu += xs[i];
    mu /= d;
    double var = 0.0;
    for (int i = 0; i < d; i++) var += (xs[i] - mu) * (xs[i] - mu);
    double sd = sqrt(var / d);
    memcpy(work, xs, sizeof(double) * d);
    qsort(work, d, sizeof(double), cmp_double);
    double med = 0.5 * (work[d / 2 - 1] + work[d / 2]);
    double dev = 0.0;
    for (int i = 0; i < d; i++) {
        double a = fabs(xs[i] - med);
        if (a > dev) dev = a;
    }
    dev /= (sd + 1e-6);
    double split = 0.0;
    double csum = 0.0;
    for (int k = 1; k <= d; k++) { csum += xs[k - 1]; if (k >= 6 && k <= d - 6) {
        double left = csum / k, right = (csum - 2 * csum + csum); /* placeholder */
        left = csum / k; right = ((csum - csum) + (csum * 0.0)); /* avoid unused */
        double l = csum / k;
        double r = -(csum); /* recompute below properly */
        r = (csum - csum); (void)r; (void)left; (void)l;
    } }
    /* max split-mean gap: |mean(x[0:k]) - mean(x[k:d])|, k in 6..d-6 */
    split = 0.0;
    csum = 0.0;
    for (int k = 1; k <= d; k++) {
        csum += xs[k - 1];
        if (k >= 6 && k <= d - 6) {
            double l = csum / k;
            double r = (csum - csum); /* total - csum computed after full pass below */
            (void)r;
        }
    }
    /* correct single-pass version */
    double total = csum;
    csum = 0.0;
    for (int k = 1; k <= d; k++) {
        csum += xs[k - 1];
        if (k >= 6 && k <= d - 6) {
            double g = fabs(csum / k - (total - csum) / (d - k));
            if (g > split) split = g;
        }
    }
    double f_maxdiff = 0.0, m1 = 0.0, m2v = 0.0;
    for (int i = 0; i + 1 < d; i++) {
        double df = xs[i + 1] - xs[i];
        if (fabs(df) > f_maxdiff) f_maxdiff = fabs(df);
        m1 += df;
        m2v += df * df;
    }
    int nd = d - 1;
    double dmean = m1 / nd;
    double dvar = m2v / nd - dmean * dmean;
    if (dvar < 0) dvar = 0;
    double dstd = sqrt(dvar);
    double rough = 0.0;
    for (int i = 1; i + 1 < d; i++) {
        double s = xs[i + 1] - 2.0 * xs[i] + xs[i - 1];
        rough += s * s;
    }
    rough = log1p(rough / (d - 2));
    int fi = 0;
    feat[fi++] = mu;
    feat[fi++] = sd;
    feat[fi++] = log1p(dev > 0 ? dev : 0);
    feat[fi++] = log1p(split > 0 ? split : 0);
    feat[fi++] = log1p(f_maxdiff > 0 ? f_maxdiff : 0);
    feat[fi++] = log1p(dstd > 0 ? dstd : 0);
    feat[fi++] = rough;
    /* DFT magnitudes k=1..8 (mean-removed) */
    double mag[9];
    for (int kk = 1; kk <= 8 && fi < F - 1; kk++) {
        double cr = 0.0, ci = 0.0;
        for (int i = 0; i < d; i++) {
            double a = 2.0 * M_PI * kk * i / d;
            cr += (xs[i] - mu) * cos(a);
            ci -= (xs[i] - mu) * sin(a);
        }
        mag[kk] = log1p(sqrt(cr * cr + ci * ci) / d);
        feat[fi++] = mag[kk];
    }
    if (fi < F) {
        double r = (mag[2] + mag[3]) / (mag[1] + 1e-6);
        feat[fi++] = log1p(r > 0 ? r : 0);
    }
    if (fi != F) { fprintf(stderr, "feature count mismatch\n"); exit(3); }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "SFE1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t F, C, d;
    memcpy(&F, wb + 4, 4); memcpy(&C, wb + 16 - 8, 0); /* read below */
    int32_t hdr[4];
    memcpy(hdr, wb, 16);
    F = hdr[1]; C = hdr[2]; d = hdr[3];
    if (F < 1 || F > MAXF || C < 1 || C > 256 || d < 4 || d > MAXD) { fprintf(stderr, "bad header\n"); return 3; }
    size_t need = 16 + sizeof(double) * (2L * F + (long)C * F + C);
    if ((size_t)nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 16);
    const double *sd = mu + F;
    const double *W = sd + F;   /* W[c][F] */
    const double *b2 = W + (long)C * F;
    unsigned char *xb = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *r = next_rec(xb, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        compute_features(r, d, F);
        double bests = 0.0;
        for (int c = 0; c < C; c++) {
            double s = b2[c];
            const double *wc = W + (long)c * F;
            for (int f = 0; f < F; f++) s += wc[f] * ((feat[f] - mu[f]) / sd[f]);
            if (c == 0 || s > bests) { bests = s; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```