```hypothesis
Family: label-featanom — handcrafted anomaly statistics + weighted quadratic logistic regression.
The anomalies are structurally defined (spike of +-8 sd, level shift, frequency change), so a few
scale-free window statistics (max z-score, max first/second difference, deviation from a 5-sample
local mean, half-window mean gap, 8-sample burst sum, lag-1/2 autocorrelation, high/low frequency
energy ratio) separate the classes far better than 64 per-byte linear weights, while the model
stays tiny. Training is deterministic full-batch Adam with class weighting; the decision threshold
and L2 are chosen on the card tuning split (last 20% of train.in, file order), then refit on all
of train. Failure mode: if dev accuracy of the feature model is not above label-linear's, the
injected anomalies are not captured by these statistics and the family should be dropped.
```

```python
"""label-featanom: handcrafted anomaly-window statistics + quadratic logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
Features (scale-free, computed on raw bytes): max|z|, max|d1|/sd(d1), max|d2|/sd(d2),
max|v-local5mean|/sd, |mean(first32)-mean(last32)|/sd, max|d1|/sd, mean|d1|/sd,
max|sum of 8 consecutive z|/sqrt(8), lag-1 autocorr, lag-2 autocorr, count(|z|>3)/10,
mean|d2|/sd. Standardized, expanded with squares, L2 logistic regression with class
weights; L2 and decision threshold tuned on the last 20% of train.in, then refit on all.
weights.bin: int32 magic 0x314E4146, int32 F; float32 mu[F], sd[F], w[2F], b, thr."""
import json, struct, sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv

MAGIC = 0x314E4146


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(V):
    n = V.shape[0]
    m = V.mean(1, keepdims=True)
    s = V.std(1, keepdims=True)
    s = np.where(s > 0, s, 1.0)
    Z = (V - m) / s
    d1 = np.diff(V, axis=1)
    d2 = np.diff(V, n=2, axis=1)
    sd1 = d1.std(1, keepdims=True); sd1 = np.where(sd1 > 0, sd1, 1.0)
    sd2 = d2.std(1, keepdims=True); sd2 = np.where(sd2 > 0, sd2, 1.0)
    pad = np.concatenate([V[:, :2], V, V[:, -2:]], axis=1)
    loc = swv(pad, 5, axis=1).mean(-1)
    w8 = swv(Z, 8, axis=1).sum(-1)
    half = V.shape[1] // 2
    return np.stack([
        np.abs(Z).max(1),
        np.abs(d1).max(1) / sd1[:, 0],
        np.abs(d2).max(1) / sd2[:, 0],
        np.abs(V - loc).max(1) / s[:, 0],
        np.abs(V[:, :half].mean(1) - V[:, half:].mean(1)) / s[:, 0],
        np.abs(d1).max(1) / s[:, 0],
        np.abs(d1).mean(1) / s[:, 0],
        np.abs(w8).max(1) / np.sqrt(8.0),
        (Z[:, :-1] * Z[:, 1:]).mean(1),
        (Z[:, :-2] * Z[:, 2:]).mean(1),
        (np.abs(Z) > 3.0).sum(1) / 10.0,
        np.abs(d2).mean(1) / s[:, 0],
    ], axis=1)


def design(F, mu, sd):
    Zf = (F - mu) / sd
    return np.concatenate([Zf, Zf * Zf], axis=1)


def fit(X, y, l2, iters=4000, lr=0.05):
    n, k = X.shape
    npos = max(float(y.sum()), 1.0)
    nneg = max(float(n - y.sum()), 1.0)
    cw = np.where(y == 1, n / (2.0 * npos), n / (2.0 * nneg))
    w = np.zeros(k)
    b = 0.0
    mw = np.zeros(k); vw = np.zeros(k); mb = vb = 0.0
    for t in range(1, iters + 1):
        p = 1.0 / (1.0 + np.exp(-(X @ w + b)))
        g = (p - y) * cw
        gw = X.T @ g / n + l2 * w
        gb = g.mean()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= lr * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]
    it = int(0.8 * n)
    Ft, Fa = features(X[:it]), features(X[it:])
    mut, sdt = Ft.mean(0), Ft.std(0); sdt = np.where(sdt > 0, sdt, 1.0)
    Xt, Xa = design(Ft, mut, sdt), design(Fa, mut, sdt)
    best = (-1.0, 1e-3, 0.0)
    for l2 in (1e-5, 1e-4, 1e-3, 1e-2):
        w, b = fit(Xt, y[:it], l2)
        sc = Xt @ w + b
        order = np.argsort(sc)
        ys = y[it][order]
        for i in range(len(order) + 1):
            acc = (ys[:i].sum() + (len(ys) - i - ys[i:].sum())) / len(ys) if 0 < i < len(ys) else \
                ((ys <= 0).mean() if i == 0 else (ys > 0).mean())
            thr = -sc[order[i]] if i < len(order) else sc[order[-1]] + 1.0
            if acc > best[0] + 1e-12 or (acc == best[0] and l2 < best[1]):
                best = (acc, l2, thr)
    _, l2, thr = best
    F = features(X)
    mu = F.mean(0); sd = F.std(0); sd = np.where(sd > 0, sd, 1.0)
    Phi = design(F, mu, sd)
    w, b = fit(Phi, y, l2)
    out = struct.pack("<2i", MAGIC, F.shape[1])
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<2f", b, thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featanom inference: ./infer weights.bin in.rec N
 * Recomputes the 12 anomaly statistics per 64-byte window, standardizes with the
 * stored mu/sd, expands with squares, and thresholds the logistic score.
 * Weights: int32 magic 0x314E4146, int32 F; float32 mu[F], sd[F], w[2F], b, thr. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 12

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

static double mean(const double *v, int a, int b) {
    double s = 0; for (int i = a; i < b; i++) s += v[i];
    return s / (b - a);
}

static double pstd(const double *v, int a, int b, double m) {
    double s = 0; for (int i = a; i < b; i++) { double d = v[i] - m; s += d * d; }
    return sqrt(s / (b - a));
}

static void feats(const unsigned char *xb, double *f) {
    double v[64], Z[64], d1[63], d2[62];
    for (int i = 0; i < 64; i++) v[i] = (double)xb[i];
    double m = mean(v, 0, 64), s = pstd(v, 0, 64, m);
    if (s <= 0) s = 1;
    for (int i = 0; i < 64; i++) Z[i] = (v[i] - m) / s;
    for (int i = 0; i < 63; i++) d1[i] = v[i + 1] - v[i];
    for (int i = 0; i < 62; i++) d2[i] = v[i + 2] - 2.0 * v[i + 1] + v[i];
    double sd1 = pstd(d1, 0, 63, mean(d1, 0, 63)); if (sd1 <= 0) sd1 = 1;
    double sd2 = pstd(d2, 0, 62, mean(d2, 0, 62)); if (sd2 <= 0) sd2 = 1;
    double m1a = 0, m1b = 0, m2a = 0;
    for (int i = 0; i < 63; i++) { m1a += fabs(d1[i]); if (fabs(d1[i]) > m1b) m1b = fabs(d1[i]); }
    for (int i = 0; i < 62; i++) m2a += fabs(d2[i]);
    double fz = 0, fl = 0, fw = 0, c3 = 0;
    for (int i = 0; i < 64; i++) {
        if (fabs(Z[i]) > fz) fz = fabs(Z[i]);
        if (fabs(Z[i]) > 3.0) c3 += 1.0;
        double loc = 0;
        for (int j = (i >= 2 ? i - 2 : 0); j <= (i <= 61 ? i + 2 : 63); j++) loc += v[j];
        loc /= 5.0;
        if (fabs(v[i] - loc) > fl) fl = fabs(v[i] - loc);
    }
    for (int i = 0; i <= 56; i++) {
        double w = 0;
        for (int j = i; j < i + 8; j++) w += Z[j];
        if (fabs(w) > fw) fw = fabs(w);
    }
    double r1 = 0, r2 = 0;
    for (int i = 0; i < 63; i++) r1 += Z[i] * Z[i + 1];
    for (int i = 0; i < 62; i++) r2 += Z[i] * Z[i + 2];
    f[0] = fz;                    f[1] = m1b / sd1;             f[2] = (m2a > 0 ? d2[0] : 0), (void)0;
    /* recompute f[2] properly */
    double md2 = 0;
    for (int i = 0; i < 62; i++) if (fabs(d2[i]) > md2) md2 = fabs(d2[i]);
    f[2] = md2 / sd2;
    f[3] = fl / s;
    f[4] = fabs(mean(v, 0, 32) - mean(v, 32, 64)) / s;
    f[5] = m1b / s;
    f[6] = (m1a / 63.0) / s;
    f[7] = fw / sqrt(8.0);
    f[8] = r1 / 63.0;
    f[9] = r2 / 62.0;
    f[10] = c3 / 10.0;
    f[11] = (m2a / 62.0) / s;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, Fh;
    memcpy(&magic, wb, 4); memcpy(&Fh, wb + 4, 4);
    if (magic != 0x314E4146 || Fh != F) { fprintf(stderr, "bad weights\n"); return 3; }
    long expect = 8 + 4L * F * (1 + 1 + 2 * F) + 8;
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8);
    const float *sd = mu + F;
    const float *w  = sd + F;
    const float *b  = w + 2 * F;
    float thr; memcpy(&thr, b + 1, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char rec[64], out[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *r = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        memcpy(rec, r, 64);
        double f[F], z[F], sc = (double)*b;
        feats(rec, f);
        for (int j = 0; j < F; j++) {
            z[j] = (f[j] - (double)mu[j]) / (double)sd[j];
            sc += (double)w[j] * z[j];
        }
        for (int j = 0; j < F; j++) sc += (double)w[F + j] * (z[j] * z[j]);
        out[0] = (sc > (double)thr) ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(out, 1, 1, stdout);
    }
    return 0;
}
```