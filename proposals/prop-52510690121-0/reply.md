```hypothesis
Family: label-sigfit — parametric sinusoid-fit features + logistic head, for periodic byte-series label tasks.
Idea: 95% of windows are a single clean noisy sinusoid. For each window, subtract the mean, matched-filter
against cos/sin at the 12 lowest DFT bins, and build 8 physical features: mean, std, peak power ratio,
residual std after removing the best sinusoid, max absolute residual (catches ±8sd spikes), second-peak
ratio (catches frequency change), max |Δx| (catches sharp level shifts), and linear slope (catches level
shift as tilt). Then a deterministic full-batch logistic regression on z-scored features.
Why it should win: the anomalies are physically interpretable deviations from a one-sinusoid model, so a
low-dimensional inductive-bias feature set should generalize better than per-byte linear tables (which see
shifted waveforms as unrelated byte patterns), and inference needs only 12×64 multiply-adds plus one dot
product — far cheaper than a 64×256×2 table walk.
Falsification: if dev accuracy of label-sigfit is below label-linear's (or not better at lower ns/item),
the feature set misses the anomaly geometry and the family should be dropped.
```

```python
"""label-sigfit: sinusoid-fit features + logistic head for periodic byte-series label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed fixed, single thread)
Features per 64-sample window (mean-removed): matched filter vs cos/sin at DFT bins 1..12; features =
mean, std, peak/total power, residual std after removing best sinusoid, max |residual|, second peak/total,
max |x_t - x_{t-1}|, linear slope. Full-batch logistic regression on z-scored features.
Weights: int32 magic 0x53494731 ("SIG1"), int32 nfeat; float32 mu[nf], sd[nf], w[nf], b."""
import json, math, struct, sys

import numpy as np

SEED = 1
NF = 8
BINS = 12
LR, ITERS = 0.5, 4000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64)
    n, d = x.shape
    t = np.arange(d, dtype=np.float64)
    ang = 2.0 * math.pi * np.outer(t, np.arange(1, BINS + 1)) / d  # (d, BINS)
    cs, sn = np.cos(ang), np.sin(ang)
    m = x.mean(axis=1, keepdims=True)
    xc = x - m
    tot = (xc ** 2).sum(axis=1)
    A = xc @ cs
    B = xc @ sn
    pw = A ** 2 + B ** 2
    arg = pw.argmax(axis=1)
    a = A[np.arange(n), arg]
    b = B[np.arange(n), arg]
    pk = pw[np.arange(n), arg]
    sorted_pw = np.sort(pw, axis=1)
    second = sorted_pw[:, -2]
    fit = a[:, None] * cs[:, arg] + b[:, None] * sn[:, arg]
    res = xc - fit
    rstd = np.sqrt(np.maximum(tot - pk, 0.0) / d)
    maxres = np.abs(res).max(axis=1)
    diff = np.abs(np.diff(x, axis=1)).max(axis=1)
    tt = t - t.mean()
    slope = (xc * tt[None, :]).sum(axis=1) / (tt ** 2).sum()
    return np.stack([m[:, 0], np.sqrt(tot / d), pk / np.maximum(tot, 1e-12), rstd,
                     maxres, second / np.maximum(tot, 1e-12), diff, slope], axis=1)


def main():
    json.load(open(sys.argv[1]))  # card read (validates task presence)
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = (F - mu) / sd
    w = np.zeros(NF)
    b = 0.0
    n = len(y)
    # class-balanced-ish weighting keeps the rare anomaly class from being ignored,
    # then logistic argmax still matches the prior through the shifted intercept
    wpos = 0.5 / max(y.mean(), 1e-6)
    wneg = 0.5 / max(1.0 - y.mean(), 1e-6)
    cw = np.where(y > 0.5, wpos, wneg)
    cw /= cw.mean()
    for _ in range(ITERS):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (cw * (p - y)) / n
        gw = Z.T @ g
        gb = g.sum()
        w -= LR * gw
        b -= LR * gb
    out = struct.pack("<ii", 0x53494731, NF)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfit: ./infer weights.bin in.rec N — sinusoid-fit features + logistic head.
 * Weights: int32 magic 0x53494731, int32 nfeat; float32 mu[nf], sd[nf], w[nf], b.
 * Each input record is 64 bytes; output is one byte: 1 if score > 0 else 0. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BINS 12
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x31 || wb[1] != 0x47 || wb[2] != 0x49 || wb[3] != 0x53) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    if (nf != NF || nw != 8 + 4L * (3 * nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + nf, *w = sd + nf, *bp = w + nf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double cs[D], sn[BINS][D];
    for (int t = 0; t < D; t++) {
        cs[t] = 1.0; /* placeholder, cos(0) unused; bin 0 not used */
        for (int k = 1; k <= BINS; k++) {
            double a = 2.0 * M_PI * (double)k * (double)t / (double)D;
            sn[k - 1][t] = sin(a);
        }
    }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *r = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double xv[D], mean = 0.0;
        for (int t = 0; t < D; t++) { xv[t] = (double)r[t]; mean += xv[t]; }
        mean /= D;
        double xc[D], tot = 0.0, tt = ((double)D - 1.0) / 2.0, slope_num = 0.0;
        for (int t = 0; t < D; t++) {
            xc[t] = xv[t] - mean;
            tot += xc[t] * xc[t];
            slope_num += xc[t] * ((double)t - tt);
        }
        double pk = -1.0, second = -1.0;
        int arg = 0;
        double A[BINS], Bv[BINS];
        for (int kb = 0; kb < BINS; kb++) {
            double a = 0.0, b = 0.0;
            for (int t = 0; t < D; t++) {
                double a2 = 2.0 * M_PI * (double)(kb + 1) * (double)t / (double)D;
                a += xc[t] * cos(a2);
                b += xc[t] * sn[kb][t];
            }
            A[kb] = a; Bv[kb] = b;
            double p = a * a + b * b;
            if (p > pk) { second = pk; pk = p; arg = kb; }
            else if (p > second) second = p;
        }
        double rstd = sqrt(tot - pk > 0.0 ? (tot - pk) / D : 0.0);
        double maxres = 0.0;
        for (int t = 0; t < D; t++) {
            double fit = A[arg] * cos(2.0 * M_PI * (double)(arg + 1) * (double)t / (double)D)
                       + Bv[arg] * sn[arg][t];
            double e = fabs(xc[t] - fit);
            if (e > maxres) maxres = e;
        }
        double diff = 0.0;
        for (int t = 1; t < D; t++) {
            double e = fabs(xv[t] - xv[t - 1]);
            if (e > diff) diff = e;
        }
        double tden = 0.0;
        for (int t = 0; t < D; t++) { double d0 = (double)t - tt; tden += d0 * d0; }
        double f[NF] = { mean, sqrt(tot / D),
                         pk / (tot > 0.0 ? tot : 1e-12),
                         rstd, maxres,
                         second / (tot > 0.0 ? tot : 1e-12),
                         diff, slope_num / tden };
        double s = (double)*bp;
        for (int j = 0; j < NF; j++) {
            double z = (f[j] - (double)mu[j]) / (sd[j] > 0.0f ? (double)sd[j] : 1.0);
            s += (double)w[j] * z;
        }
        unsigned char out = s > 0.0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```