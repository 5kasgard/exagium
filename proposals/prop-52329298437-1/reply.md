```hypothesis
Family: label-anostat — a robust-statistics + spectral feature set (raw bytes, first/second differences, residual stats from a running median-5 filter, first 12 DFT magnitudes, max |diff|) fed to a single L2-regularized logistic layer trained with balanced class weights and Adam. The three anomaly types are exactly what these features separate: spikes and level shifts break the median-filter residual and the difference stats, frequency changes move DFT energy between bins, while pure sinusoids leave all of them flat. A linear head on monotone, physically-motivated features should reach the ~0.98 front (like feat-mlp/anofeat) at a few thousand instructions per item, far below 493588, and beat label-linear (~0.9x on such structured data). Folded feature standardization makes inference a single 204-length dot product. Failure mode: if the features do not separate frequency changes from noisy sinusoids, dev accuracy will stall near the majority floor + a few points (<0.96), showing the handcrafted features are insufficient and a learned representation (MLP/conv) is needed.
```

```python
"""label-anostat: robust-statistics + spectral features -> logistic regression for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features per 64-byte window (all in byte units, order fixed):
  raw bytes (d), first diffs (d-1), second diffs (d-2),
  log1p |DFT| bins 1..12 of the raw byte series (DC-free, so level shifts do not leak in),
  max |x - medfilt5(x)|, count(|x - medfilt5(x)| > 3*resid_sd), max |first diff|.
Features are standardized with train statistics, which are folded into the exported weights, so
infer.c only computes features and one dot product.
Weights file: int32 magic 0x414E5331, F (feature count), d (bytes per item), 0; then F+1 float32 (w, b).
Class 1 iff w.f + b > 0."""
import json, math, struct, sys

import numpy as np

SEED, EPOCHS, LR, L2, BATCH, BINS = 1, 200, 0.05, 1e-4, 128, 12
MAGIC = 0x414E5331


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(V):
    n, d = V.shape
    x = V.astype(np.float64)
    padded = np.pad(x, ((0, 0), (2, 2)), mode="edge")
    win = np.stack([padded[:, j:j + d] for j in range(5)], axis=0)
    med = np.median(win, axis=0)
    resid = x - med
    sr = resid.std(axis=1) + 1e-9
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    k = np.arange(1, BINS + 1)
    ang = 2.0 * np.pi * np.outer(k, np.arange(d)) / d
    mags = np.hypot(x @ np.cos(ang).T, x @ np.sin(ang).T)
    extra = np.stack([
        np.abs(resid).max(axis=1),
        (np.abs(resid) > 3.0 * sr[:, None]).sum(axis=1).astype(np.float64),
        np.abs(d1).max(axis=1),
    ], axis=1)
    return np.concatenate([x, d1, d2, mags, extra], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X[:1]).shape[1]
    Fx = features(X)
    mu, sd = Fx.mean(axis=0), Fx.std(axis=0) + 1e-9
    Z = (Fx - mu) / sd
    n = len(y)
    cnt = np.bincount(y.astype(np.int64), minlength=2)
    cw = n / (2.0 * np.maximum(cnt, 1))[y.astype(np.int64)]
    rng = np.random.default_rng(SEED)
    w = np.zeros(F)
    b = 0.0
    mw = np.zeros(F); vw = np.zeros(F)
    mb = vb = 0.0
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, c = Z[idx], y[idx], cw[idx]
            p = 1.0 / (1.0 + np.exp(-np.clip(z @ w + b, -30.0, 30.0)))
            g = (p - yy) * c
            gw = (g[:, None] * z).mean(axis=0) + L2 * w
            gb = g.mean()
            t += 1
            mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    wf = (w / sd).astype(np.float64)
    bf = float(b - mu @ wf)
    out = struct.pack("<4i", MAGIC, F, d, 0) + wf.astype("<f4").tobytes() + struct.pack("<f", bf)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anostat inference: ./infer weights.bin in.rec N
 * Recomputes the robust-statistics + spectral features (see train.py) and applies one linear score.
 * Weights: int32 magic 0x414E5331, F, d, 0; then F+1 float32 (w, b). Output byte = score > 0 ? 1 : 0. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BINS 12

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double med_of(double *a, int n) { /* a modified in place */
    qsort(a, (size_t)n, sizeof(double), cmpd);
    return a[n / 2];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E5331) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], d = hd[2];
    if (d < BINS || d > 65536 || F != 3 * d + 12 ||
        nw != 16 + 4L * ((long)F + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *w = (const float *)(hd + 4);
    float bf = w[F];
    /* DFT tables for bins 1..BINS */
    double *ct = malloc(sizeof(double) * BINS * d), *st = malloc(sizeof(double) * BINS * d);
    for (int k = 0; k < BINS; k++)
        for (int j = 0; j < d; j++) {
            double a = 2.0 * M_PI * (k + 1) * j / d;
            ct[k * d + j] = cos(a); st[k * d + j] = sin(a);
        }
    double *v = malloc(sizeof(double) * d);
    double *resid = malloc(sizeof(double) * d);
    double *win = malloc(sizeof(double) * 5);
    double *f = malloc(sizeof(double) * F);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) v[j] = (double)xi[j];
        /* median-5 filter with edge replication, residual stats */
        double maxres = 0.0, sres = 0.0, sres2 = 0.0;
        for (int j = 0; j < d; j++) {
            int m = 0;
            for (int o = -2; o <= 2; o++) {
                int jj = j + o; if (jj < 0) jj = 0; if (jj > d - 1) jj = d - 1;
                win[m++] = v[jj];
            }
            double med = med_of(win, 5);
            resid[j] = v[j] - med;
            double ar = fabs(resid[j]);
            if (ar > maxres) maxres = ar;
            sres += resid[j]; sres2 += resid[j] * resid[j];
        }
        double sdr = sqrt(sres2 / d - (sres / d) * (sres / d)) + 1e-9;
        int cnt = 0;
        for (int j = 0; j < d; j++) if (fabs(resid[j]) > 3.0 * sdr) cnt++;
        /* feature vector */
        int o = 0;
        for (int j = 0; j < d; j++) f[o++] = v[j];
        double maxd1 = 0.0;
        for (int j = 0; j + 1 < d; j++) {
            double g1 = v[j + 1] - v[j];
            if (fabs(g1) > maxd1) maxd1 = fabs(g1);
            f[o++] = g1;
        }
        for (int j = 0; j + 2 < d; j++) f[o++] = v[j + 2] - 2.0 * v[j + 1] + v[j];
        for (int kk = 0; kk < BINS; kk++) {
            double re = 0.0, im = 0.0;
            const double *c = ct + kk * d, *s = st + kk * d;
            for (int j = 0; j < d; j++) { re += v[j] * c[j]; im += v[j] * s[j]; }
            f[o++] = log1p(sqrt(re * re + im * im));
        }
        f[o++] = maxres;
        f[o++] = (double)cnt;
        f[o++] = maxd1;
        double score = (double)bf;
        for (int t2 = 0; t2 < F; t2++) score += (double)w[t2] * f[t2];
        unsigned char out = score > 0.0 ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```