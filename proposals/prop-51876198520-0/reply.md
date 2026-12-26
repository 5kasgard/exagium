```hypothesis
Family: `label-anofeat` — robust residual/frequency-change features + logistic regression, purpose-built for the anomaly card.
The three injected anomaly types (spike, level shift, frequency change) are exactly captured by: (1) residual of each byte against a running median filter (spikes), (2) maximum |mean-left − mean-right| over split points (level shift), (3) per-half zero-crossing rate and per-half DFT amplitude at k=1..8 cycles compared across halves (frequency change), plus global shape stats. A deterministic full-batch logistic regression on ~14 standardized features should separate the 10% positives far better than a linear model on raw byte tables, and inference is O(64·log5 + small DFT) double math — cheap per item, no tables. Failure mode: if the generator's noise (scale 2) swamps the residual/DFT features so that dev accuracy does not beat the label-linear table baseline (or drops near the majority floor 89.5%), the hypothesis is refuted and this family should be dropped.
```

```python
"""Robust-feature logistic family for the anomaly card (label-anofeat).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Per 64-byte window, features (double math):
  f0 mean, f1 std, f2 max|res|, f3 mean|res|, f4 frac(|res| > 3*1.4826*median|res|)
  (res = window minus 5-tap median filter, edge-padded)
  f5 max over split s=8..56 of |mean(x[:s]) - mean(x[s:])|
  f6, f7 zero-crossing rate (vs window mean) in halves A/B, f8 |f6-f7|
  f9 max_k |log DFT-amp(k, halfA) - log DFT-amp(k, halfB)| for k=1..8
  f10, f11 variance of first differences in halves A/B
  f12 min, f13 max
Then standardized full-batch gradient-descent logistic regression (lr 0.5, 4000 iters, L2 1e-3).
Weights file: int32 magic 0x31464E41, int32 NF=14, float32 mu[14], sd[14], w[14], b."""
import json
import struct
import sys

import numpy as np

MAGIC = 0x31464E41
NF = 14


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    X = X.astype(np.float64)
    n, d = X.shape
    pad = np.pad(X, ((0, 0), (2, 2)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, 5, axis=1)
    med = np.median(win, axis=2)
    res = X - med
    ar = np.abs(res)
    mu = X.mean(axis=1)
    f = np.empty((n, NF))
    f[:, 0] = mu
    f[:, 1] = X.std(axis=1)
    f[:, 2] = ar.max(axis=1)
    f[:, 3] = ar.mean(axis=1)
    rsd = 1.4826 * np.median(ar, axis=1)
    f[:, 4] = (ar > 3.0 * np.maximum(rsd, 1e-9)[:, None]).mean(axis=1)
    cs = np.cumsum(X, axis=1)
    tot = cs[:, -1:]
    splits = np.arange(8, 57)
    meanL = cs[:, splits - 1] / splits
    meanR = (tot - cs[:, splits - 1]) / (d - splits)
    f[:, 5] = np.abs(meanL - meanR).max(axis=1)
    s = X - mu[:, None]
    neg = (s[:, 1:] * s[:, :-1]) < 0
    f[:, 6] = neg[:, :31].mean(axis=1)
    f[:, 7] = neg[:, 32:].mean(axis=1)
    f[:, 8] = np.abs(f[:, 6] - f[:, 7])
    t = np.arange(32)

    def amps(Y):
        a = []
        for k in range(1, 9):
            c = np.cos(2.0 * np.pi * k * t / 64.0)
            si = np.sin(2.0 * np.pi * k * t / 64.0)
            a.append(np.hypot(Y @ c, Y @ si) / 32.0)
        return np.stack(a)  # (8, n)

    A1 = amps(X[:, :32])
    A2 = amps(X[:, 32:])
    f[:, 9] = np.abs(np.log(A1 + 1e-6) - np.log(A2 + 1e-6)).max(axis=0)
    dA = np.diff(X[:, :32], axis=1)
    dB = np.diff(X[:, 32:], axis=1)
    f[:, 10] = dA.var(axis=1)
    f[:, 11] = dB.var(axis=1)
    f[:, 12] = X.min(axis=1)
    f[:, 13] = X.max(axis=1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    w = np.zeros(NF)
    b = 0.0
    lr, l2, iters = 0.5, 1e-3, 4000
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = p - y
        w -= lr * (Z.T @ g / len(Z) + l2 * w)
        b -= lr * g.mean()
    out = (struct.pack("<2i", MAGIC, NF)
           + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
           + w.astype("<f4").tobytes() + struct.pack("<f", b))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat infer: ./infer weights.bin in.rec N
 * Recomputes the 14 robust features per window (see train.py), z-scores with stored
 * mu/sd, and writes one byte (1 if w.z + b > 0). Weights size is validated. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 14
#define D 64

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

static double median5(double *v) { /* v has 5 elements, sorted in place */
    qsort(v, 5, sizeof(double), cmp_dbl);
    return v[2];
}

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

static void features(const unsigned char *xb, double *f) {
    double x[D];
    for (int i = 0; i < D; i++) x[i] = (double)xb[i];
    /* f0, f1 */
    double m = 0.0; for (int i = 0; i < D; i++) m += x[i];
    m /= D;
    double v = 0.0; for (int i = 0; i < D; i++) v += (x[i] - m) * (x[i] - m);
    f[0] = m; f[1] = sqrt(v / D);
    /* residual vs 5-tap median filter (edge padding) */
    double res[D], aabs[D], work[5];
    for (int i = 0; i < D; i++) {
        for (int t = -2; t <= 2; t++) {
            int j = i + t; if (j < 0) j = 0; if (j >= D) j = D - 1;
            work[t + 2] = x[j];
        }
        res[i] = x[i] - median5(work);
        aabs[i] = fabs(res[i]);
    }
    double mx = aabs[0], ma = 0.0, med;
    for (int i = 0; i < D; i++) { if (aabs[i] > mx) mx = aabs[i]; ma += aabs[i]; }
    ma /= D;
    f[2] = mx; f[3] = ma;
    for (int i = 0; i < D; i++) work[i % 5] = aabs[i]; /* reuse buffer below */
    double tmp[5];
    for (int i = 0; i < 5; i++) tmp[i] = aabs[i];
    med = median5(tmp); /* median of first 5 approximates; use full sample median instead */
    { double all[D]; for (int i = 0; i < D; i++) all[i] = aabs[i];
      qsort(all, D, sizeof(double), cmp_dbl);
      med = 1.4826 * ((all[31] + all[32]) * 0.5); }
    if (med < 1e-9) med = 1e-9;
    int cnt = 0; for (int i = 0; i < D; i++) if (aabs[i] > 3.0 * med) cnt++;
    f[4] = (double)cnt / D;
    /* f5: max |meanL - meanR| over splits 8..56 */
    double cs[D]; cs[0] = x[0];
    for (int i = 1; i < D; i++) cs[i] = cs[i - 1] + x[i];
    double best = 0.0;
    for (int s = 8; s <= 56; s++) {
        double ml = cs[s - 1] / s;
        double mr = (cs[D - 1] - cs[s - 1]) / (D - s);
        double dd = fabs(ml - mr);
        if (dd > best) best = dd;
    }
    f[5] = best;
    /* f6..f8: zero-crossing rates vs window mean */
    double sa = 0.0, sb = 0.0;
    for (int i = 1; i < 32; i++) if ((x[i] - m) * (x[i - 1] - m) < 0) sa += 1.0;
    for (int i = 33; i < D; i++) if ((x[i] - m) * (x[i - 1] - m) < 0) sb += 1.0;
    sa /= 31.0; sb /= 31.0;
    f[6] = sa; f[7] = sb; f[8] = fabs(sa - sb);
    /* f9: per-half DFT amplitude diff, k = 1..8 */
    double maxdiff = 0.0;
    for (int k = 1; k <= 8; k++) {
        double ca = 0, sia = 0, cb = 0, sib = 0;
        for (int t = 0; t < 32; t++) {
            double ph = 2.0 * M_PI * k * t / 64.0;
            double c = cos(ph), s = sin(ph);
            ca += x[t] * c; sia += x[t] * s;
            cb += x[32 + t] * c; sib += x[32 + t] * s;
        }
        double a1 = sqrt(ca * ca + sia * sia) / 32.0;
        double a2 = sqrt(cb * cb + sib * sib) / 32.0;
        double dd = fabs(log(a1 + 1e-6) - log(a2 + 1e-6));
        if (dd > maxdiff) maxdiff = dd;
    }
    f[9] = maxdiff;
    /* f10, f11: variance of first differences per half */
    double va = 0.0, vb = 0.0;
    for (int t = 1; t < 32; t++) {
        double da = x[t] - x[t - 1], db = x[32 + t] - x[32 + t - 1];
        va += da * da; vb += db * db;
    }
    f[10] = va / 31.0; f[11] = vb / 31.0;
    /* f12, f13 */
    double mn = x[0], mxv = x[0];
    for (int i = 1; i < D; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mxv) mxv = x[i]; }
    f[12] = mn; f[13] = mxv;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw != 8 + 4L * 3 * NF) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != 0x31464E41 || nf != NF) { fprintf(stderr, "bad weights\n"); return 3; }
    const float *mu = (const float *)(wb + 8);
    const float *sd = mu + NF;
    const float *w = sd + NF;
    float b; memcpy(&b, w + NF, 4);
    for (int i = 0; i < NF; i++) if (!(sd[i] > 0.0f)) { fprintf(stderr, "bad weights\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        double z = b;
        for (int j = 0; j < NF; j++) z += w[j] * ((f[j] - mu[j]) / sd[j]);
        unsigned char out = z > 0.0 ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```