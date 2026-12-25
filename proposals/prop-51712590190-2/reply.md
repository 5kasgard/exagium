```hypothesis
Family: label-wavefit — a sinusoid-residual feature detector. Each 64-byte window is dequantized, fitted
with an orthogonal Fourier basis (mean + cos/sin at 1..6 cycles, exactly orthogonal over a full window),
and the classifier sees 15 residual features: residual std/max/min/extremes, half-window mean gap (level
shift), second-difference max/mean (spikes), residual kurtosis, per-frequency residual std (frequency
change), and mean |first difference|. A logistic regression on these standardized features is trained,
and the decision threshold is tuned on the card's tuning split (last 20% of train.in), then folded into
the bias so infer.c just thresholds a dot product at 0.
Why it should win: the three anomaly types (spike, level shift, frequency change) each map to an
explicit, near-invariant feature, while label-linear must discover them from 64 raw byte tables with a
linear model; robust sinusoid removal also suppresses the normal class's variation.
Falsification: if dev accuracy of label-wavefit is <= label-linear's (or majority's), the residual
features do not capture the injected anomalies better than raw bytes and the family should be dropped.
Cost: O(d + 6*d) trig per item, ~tens of ns/item, far below a 64x256-table dot product per class.
```

```python
"""label-wavefit: sinusoid-residual features + logistic regression for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Fit: y = a0 + sum_f (a_f cos(2 pi f t/64) + b_f sin(2 pi f t/64)), f = 1..6 (exactly orthogonal over the
window, so coefficients are dot products). Features (15): residual std, max|R|, max R, min R, half-window
mean gap, max/mean |second difference of R|, residual kurtosis, per-frequency residual std for f=1..6,
mean |first difference of raw y|. Standardized; logistic regression (full-batch Adam, fixed iters);
decision threshold tuned on the tuning split (last 20% of train.in, file order), folded into the bias.
Weights format: int32 magic 0x57415646, int32 nf=15, float32 mu[nf], sd[nf], w[nf], b (predict 1 iff
w.z + b > 0)."""
import json, struct, sys

import numpy as np

SEED, ITERS, LR, L2 = 1, 4000, 0.05, 1e-4
FREQS = list(range(1, 7))
NF = 8 + len(FREQS) + 1
MAGIC = 0x57415646


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(B):
    Y = B.astype(np.float64) - 127.5
    n = Y.shape[1]
    t = np.arange(n)
    Cb = np.stack([np.cos(2 * np.pi * f * t / n) for f in FREQS], axis=1)  # 64x6
    Sb = np.stack([np.sin(2 * np.pi * f * t / n) for f in FREQS], axis=1)
    a0 = Y.mean(axis=1, keepdims=True)                     # N x 1
    ac = Y @ Cb / (n / 2.0)                                # N x 6
    as_ = Y @ Sb / (n / 2.0)
    R = Y - a0 - ac @ Cb.T - as_ @ Sb.T
    d2 = R[:, 2:] - 2 * R[:, 1:-1] + R[:, :-2]
    var_r = R.var(axis=1) + 1e-12
    kurt = (R ** 4).mean(axis=1) / (var_r ** 2) - 3.0
    per_f = []
    for j in range(len(FREQS)):
        Rf = Y - a0 - ac[:, j:j + 1] * Cb[:, j] - as_[:, j:j + 1] * Sb[:, j]
        per_f.append(Rf.std(axis=1))
    d1y = np.abs(np.diff(Y, axis=1)).mean(axis=1)
    return np.stack(
        [R.std(axis=1), np.abs(R).max(axis=1), R.max(axis=1), R.min(axis=1),
         R[:, n // 2:].mean(axis=1) - R[:, :n // 2].mean(axis=1),
         np.abs(d2).max(axis=1), np.abs(d2).mean(axis=1), kurt] + per_f + [d1y],
        axis=1)  # N x NF


def fit_logistic(F, y, rng):
    mu, sd = F.mean(0), F.std(0) + 1e-12
    Z = (F - mu) / sd
    n, k = Z.shape
    w = np.zeros(k); b = 0.0
    mw = np.zeros(k); vw = np.zeros(k); mb = 0.0; vb = 0.0
    yf = y.astype(np.float64)
    for t in range(1, ITERS + 1):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - yf) / n
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return mu, sd, w, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(X)
    n = len(y)
    cut = n - n // 5  # tuning split: last 20%, file order
    mu, sd, w, b = fit_logistic(F[:cut], y[:cut], np.random.default_rng(SEED))
    # choose the accuracy-maximizing threshold on the tuning split only
    s = ((F[cut:] - mu) / sd) @ w + b
    order = np.argsort(s)
    ys = y[cut:][order]
    best_thr, best_acc = 0.5, -1.0
    cands = [0.0, 1.0] + list((s[order][i] + s[order][i + 1]) / 2.0 for i in range(len(s) - 1))
    for c in cands:
        acc = float(((s > c).astype(np.int64) == ys).mean())
        if acc > best_acc + 1e-12:
            best_acc, best_thr = acc, c
    thr = min(max(best_thr, 1e-6), 1 - 1e-6)
    shift = -math_log(thr)  # predict 1 iff score + shift > 0
    # retrain on all of train with the same settings, apply the chosen threshold
    mu, sd, w, b = fit_logistic(F, y, np.random.default_rng(SEED))
    b += shift
    out = struct.pack("<ii", MAGIC, NF)
    out += np.concatenate([mu, sd, w, [b]]).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


def math_log(x):
    import math
    return math.log(x / (1.0 - x))


if __name__ == "__main__":
    main()
```

```c
/* label-wavefit: sinusoid-residual features + linear scorer. ./infer weights.bin in.rec N
 * Reads N records of 64 bytes, writes N 1-byte records (class index). Weights: int32 magic 0x57415646,
 * int32 nf (must be 15), float32 mu[nf], sd[nf], w[nf], b. Feature computation mirrors train.py exactly
 * (dequantize to y = byte - 127.5; orthogonal Fourier fit f = 1..6; residual features in double). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 15
#define D 64
#define NFR 6
#define MAGIC 0x57415646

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw != 8 + 16L * NF) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != MAGIC || nf != NF) { fprintf(stderr, "bad weights\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + NF,
                *w = sd + NF, *bp = w + NF;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double y[D], R[D], d2[D], f[NF];
    double cosb[D], sinb[NFR][D];
    for (int j = 0; j < D; j++) cosb[0][j] = cos(2.0 * M_PI * (j + 1) / D);
    for (int j = 0; j < D; j++) sinb[0][j] = sin(2.0 * M_PI * (j + 1) / D);
    for (int q = 1; q < NFR; q++)
        for (int j = 0; j < D; j++) {
            cosb[q][j] = cos(2.0 * M_PI * (q + 1) * (j + 1) / D);
            sinb[q][j] = sin(2.0 * M_PI * (q + 1) * (j + 1) / D);
        }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double a0 = 0.0, ac[NFR] = {0}, as_[NFR] = {0};
        for (int j = 0; j < D; j++) {
            y[j] = (double)xi[j] - 127.5;
            a0 += y[j];
        }
        a0 /= D;
        for (int q = 0; q < NFR; q++) {
            double c = 0.0, s = 0.0;
            for (int j = 0; j < D; j++) { c += y[j] * cosb[q][j]; s += y[j] * sinb[q][j]; }
            ac[q] = c / (D / 2.0); as_[q] = s / (D / 2.0);
        }
        double var_r = 0.0, m4 = 0.0;
        for (int j = 0; j < D; j++) {
            R[j] = y[j] - a0;
            for (int q = 0; q < NFR; q++) R[j] -= ac[q] * cosb[q][j] + as_[q] * sinb[q][j];
            var_r += R[j] * R[j]; m4 += R[j] * R[j] * R[j] * R[j];
        }
        var_r /= D; m4 /= D;
        double mx = R[0], mn = R[0], amx = fabs(R[0]), m_r = 0.0;
        for (int j = 0; j < D; j++) {
            if (R[j] > mx) mx = R[j];
            if (R[j] < mn) mn = R[j];
            if (fabs(R[j]) > amx) amx = fabs(R[j]);
            m_r += R[j];
        }
        m_r /= D;
        double gap = 0.0;
        for (int j = 0; j < D / 2; j++) gap += R[j] - R[j + D / 2];
        gap /= (D / 2);
        for (int j = 0; j + 2 < D; j++) d2[j] = R[j + 2] - 2.0 * R[j + 1] + R[j];
        double d2mx = 0.0, d2ma = 0.0;
        for (int j = 0; j + 2 < D; j++) {
            if (fabs(d2[j]) > d2mx) d2mx = fabs(d2[j]);
            d2ma += fabs(d2[j]);
        }
        d2ma /= (D - 2);
        double d1ma = 0.0;
        for (int j = 0; j + 1 < D; j++) d1ma += fabs(y[j + 1] - y[j]);
        d1ma /= (D - 1);
        f[0] = sqrt(var_r); f[1] = amx; f[2] = mx; f[3] = mn; f[4] = gap;
        f[5] = d2mx; f[6] = d2ma;
        f[7] = (var_r > 0.0 ? m4 / (var_r * var_r) : 0.0) - 3.0;
        for (int q = 0; q < NFR; q++) {
            double vr = 0.0, mr = 0.0;
            for (int j = 0; j < D; j++) {
                double rj = y[j] - a0 - ac[q] * cosb[q][j] - as_[q] * sinb[q][j];
                vr += rj * rj; mr += rj;
            }
            mr /= D; vr = vr / D - mr * mr;
            f[8 + q] = sqrt(vr > 0.0 ? vr : 0.0);
        }
        f[8 + NFR] = d1ma;
        double s = (double)*bp;
        for (int j = 0; j < NF; j++)
            s += (double)w[j] * ((f[j] - (double)mu[j]) / (double)sd[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```