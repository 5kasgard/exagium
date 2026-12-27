```hypothesis
Family: label-handfeat — a handcrafted-feature linear scorer for anomaly windows. Instead of learning
from raw bytes, extract 14 interpretable statistics matched to the three injection types: spike energy
(max |2nd difference|), level shifts (max sliding mean jump, half-mean gap), and frequency changes
(zero-crossing and lag-1/lag-8 product gaps between halves), plus plain stats (mean, std, extremes,
first-difference stats). A balanced weighted logistic regression on these features, with the decision
threshold tuned on the card's tuning split (last 20% of train), should beat label-linear because the
anomaly types are exactly what these statistics expose, and it will be far cheaper per item (one pass
of O(d) arithmetic, no 64x256 table lookups). Failure mode: if injections are not separable by these
statistics (e.g. they only shift high-order structure), dev accuracy will fall to the ~90% majority
floor or below label-linear, and the family should be dropped.
```

```python
"""Handcrafted-feature logistic scorer for the anomaly task (family label-handfeat).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features (float64, computed identically in infer.c): mean, std, max, min, max|d1|, mean|d1|, max|d2|,
max sliding-mean jump (w=8), max sliding-mean jump (w=4), half-mean gap, zero-crossing half gap,
lag-1 product half gap, lag-8 product half gap, |d1| half gap. Balanced logistic regression (Adam,
full batch), threshold tuned on the tuning split (last 20% of train.in, file order), then retrained
on all of train. Weights: int32 magic 0x314C4546, F, C=2, 0; float32 mu[F], sd[F], wd[F], bd, t."""
import json, math, struct, sys

import numpy as np

F = 14
EPOCHS, LR, L2 = 6000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    y = (X.astype(np.float64) * 8.0 - 1020.0) / 255.0
    n = y.shape[0]
    d1 = y[:, 1:] - y[:, :-1]
    d2 = y[:, 2:] - 2.0 * y[:, 1:-1] + y[:, :-2]
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(y, axis=1)], axis=1)
    S8 = (cs[:, 8:] - cs[:, :-8]) / 8.0
    S4 = (cs[:, 4:] - cs[:, :-4]) / 4.0
    shift8 = np.abs(S8[:, 1:50] - S8[:, :49]).max(axis=1)
    shift4 = np.abs(S4[:, 1:57] - S4[:, :56]).max(axis=1)
    s = np.sign(d1)
    zc_a = (s[:, :31] != s[:, 1:32]).sum(axis=1).astype(np.float64)
    zc_b = (s[:, 32:62] != s[:, 33:63]).sum(axis=1).astype(np.float64)
    lag1 = (y[:, :31] * y[:, 1:32]).mean(axis=1) - (y[:, 32:63] * y[:, 33:64]).mean(axis=1)
    lag8 = (y[:, :24] * y[:, 8:32]).mean(axis=1) - (y[:, 32:56] * y[:, 40:64]).mean(axis=1)
    dh1 = np.abs(d1[:, :31]).mean(axis=1) - np.abs(d1[:, 32:63]).mean(axis=1)
    return np.stack([y.mean(1), y.std(1), y.max(1), y.min(1),
                     np.abs(d1).max(1), np.abs(d1).mean(1), np.abs(d2).max(1),
                     shift8, shift4, y[:, :32].mean(1) - y[:, 32:].mean(1),
                     zc_a - zc_b, lag1, lag8, dh1], axis=1)


def fit(Xf, y):
    mu, sd = Xf.mean(0), Xf.std(0)
    sd[sd == 0] = 1.0
    Z = (Xf - mu) / sd
    n = len(y)
    pos = max(float(y.sum()), 1.0)
    w = np.where(y == 1, 0.5 / pos, 0.5 / (n - pos))
    wd, bd = np.zeros(F), 0.0
    mw, vw, mb, vb = 0.0, 0.0, 0.0, 0.0
    mw = np.zeros(F); vw = np.zeros(F)
    for t in range(1, EPOCHS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ wd + bd)))
        r = w * (p - y)
        gw = Z.T @ r + L2 * wd
        gb = float(r.sum())
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        wd -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        bd -= LR * (mb / (1 - 0.9 ** t)) / (math.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return mu, sd, wd, bd


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    m = len(y)
    cut = m - m // 5
    mu, sd, wd, bd = fit(feats(X[:cut]), y[:cut])
    Zt = (feats(X[cut:]) - mu) / sd
    p = 1.0 / (1.0 + np.exp(-(Zt @ wd + bd)))
    best_t, best_acc = 0.5, -1.0
    for t in np.unique(p):
        acc = float(((p >= t).astype(np.float64) == y[cut:]).mean())
        if acc > best_acc:
            best_acc, best_t = acc, float(t)
    mu, sd, wd, bd = fit(feats(X), y)
    out = struct.pack("<4i", 0x314C4546, F, 2, 0)
    out += np.concatenate([mu, sd, wd, [bd, best_t]]).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-handfeat infer: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x314C4546, F, C=2, 0; float32 mu[F], sd[F], wd[F], bd, t.
 * Computes the same 14 features as train.py (double precision), scores p = sigmoid(wd.z + bd),
 * outputs byte 1 if p >= t else 0. */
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

#define F 14
#define D 64

static void features(const unsigned char *xb, double *f) {
    double y[D];
    for (int j = 0; j < D; j++) y[j] = ((double)xb[j] * 8.0 - 1020.0) / 255.0;
    double d1[D - 1], d2[D - 2];
    for (int i = 0; i < D - 1; i++) d1[i] = y[i + 1] - y[i];
    for (int i = 0; i < D - 2; i++) d2[i] = y[i + 2] - 2.0 * y[i + 1] + y[i];
    double mu = 0.0;
    for (int i = 0; i < D; i++) mu += y[i];
    mu /= D;
    double var = 0.0;
    for (int i = 0; i < D; i++) { double d = y[i] - mu; var += d * d; }
    var /= D;
    double maxy = y[0], miny = y[0];
    for (int i = 1; i < D; i++) { if (y[i] > maxy) maxy = y[i]; if (y[i] < miny) miny = y[i]; }
    double maxd1 = 0.0, sumd1 = 0.0, maxd2 = 0.0;
    for (int i = 0; i < D - 1; i++) { double a = fabs(d1[i]); if (a > maxd1) maxd1 = a; sumd1 += a; }
    for (int i = 0; i < D - 2; i++) { double a = fabs(d2[i]); if (a > maxd2) maxd2 = a; }
    double s8[57], s4[61];
    for (int k = 0; k <= 56; k++) { double t = 0; for (int j = 0; j < 8; j++) t += y[k + j]; s8[k] = t / 8.0; }
    for (int k = 0; k <= 60; k++) { double t = 0; for (int j = 0; j < 4; j++) t += y[k + j]; s4[k] = t / 4.0; }
    double shift8 = 0.0, shift4 = 0.0;
    for (int k = 0; k <= 48; k++) { double a = fabs(s8[k + 1] - s8[k]); if (a > shift8) shift8 = a; }
    for (int k = 0; k <= 56; k++) { double a = fabs(s4[k + 1] - s4[k]); if (a > shift4) shift4 = a; }
    double ma = 0.0, mb = 0.0;
    for (int i = 0; i < 32; i++) { ma += y[i]; mb += y[32 + i]; }
    ma /= 32.0; mb /= 32.0;
    int sg[D - 1];
    for (int i = 0; i < D - 1; i++) sg[i] = d1[i] > 0 ? 1 : (d1[i] < 0 ? -1 : 0);
    int zc_a = 0, zc_b = 0;
    for (int i = 0; i <= 30; i++) if (sg[i] != sg[i + 1]) zc_a++;
    for (int i = 32; i <= 61; i++) if (sg[i] != sg[i + 1]) zc_b++;
    double l1a = 0.0, l1b = 0.0;
    for (int i = 0; i <= 30; i++) l1a += y[i] * y[i + 1];
    for (int i = 32; i <= 62; i++) l1b += y[i] * y[i + 1];
    l1a /= 31.0; l1b /= 31.0;
    double l8a = 0.0, l8b = 0.0;
    for (int i = 0; i <= 23; i++) l8a += y[i] * y[i + 8];
    for (int i = 32; i <= 55; i++) l8b += y[i] * y[i + 8];
    l8a /= 24.0; l8b /= 24.0;
    double ah = 0.0, bh = 0.0;
    for (int i = 0; i <= 30; i++) ah += fabs(d1[i]);
    for (int i = 32; i <= 62; i++) bh += fabs(d1[i]);
    ah /= 31.0; bh /= 31.0;
    f[0] = mu; f[1] = sqrt(var); f[2] = maxy; f[3] = miny;
    f[4] = maxd1; f[5] = sumd1 / (D - 1); f[6] = maxd2;
    f[7] = shift8; f[8] = shift4; f[9] = ma - mb;
    f[10] = (double)(zc_a - zc_b); f[11] = l1a - l1b; f[12] = l8a - l8b; f[13] = ah - bh;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t h0, hF, hC, hZ;
    memcpy(&h0, wb, 4); memcpy(&hF, wb + 4, 4); memcpy(&hC, wb + 8, 4); memcpy(&hZ, wb + 12, 4);
    if (h0 != 0x314C4546 || hF != F || hC != 2 || hZ != 0 ||
        nw != 16 + 4L * (3 * F + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16), *sd = mu + F, *wd = sd + F;
    float bd, thr;
    memcpy(&bd, wd + F, 4); memcpy(&thr, wd + F + 1, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[F];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        double z = (double)bd;
        for (int j = 0; j < F; j++) z += (double)wd[j] * ((f[j] - (double)mu[j]) / (double)sd[j]);
        double p = 1.0 / (1.0 + exp(-z));
        unsigned char out = (p >= (double)thr) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```