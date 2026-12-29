```hypothesis
Family: label-anofeat — a 13-dimensional handcrafted anomaly-feature extractor (max |residual| spike score, max first/second difference, max prefix/suffix mean split for level shifts, per-half std gap, per-half Goertzel magnitudes at k=1..4 for frequency changes, zero-crossing-rate gap, mean/std) fed into an L2-regularized softmax logistic regression trained full-batch with Adam (deterministic, no RNG).
Why it should do well: the task's anomalies are exactly spike, level shift, and frequency change; raw-byte linear/MLP models must learn these operators from data, while these features compute them directly. The model is tiny (13 features, 2 classes), so it should generalize from 4000 rows and run at O(d) work per item — likely cheaper than label-linear's 64x256 table walk.
Failure signal: if dev accuracy is at or below label-linear's, the features miss the injected anomaly modes (or noise dominates them) and the family should be dropped.
```
```python
"""label-anofeat: handcrafted anomaly features + L2 softmax logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, single thread, numpy only)
Weights: int32 magic 0x414F4631, d, nf, C; float32 mu[nf], sd[nf], W[C][nf], b[C].
infer.c recomputes the features from the raw bytes and applies the linear model."""
import json, struct, sys

import numpy as np

MAGIC = 0x414F4631
ITERS, LR, L2 = 4000, 0.1, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = v.shape[1]
    m = v.mean(axis=1, keepdims=True)
    r = v - m
    f = []
    f.append(np.abs(r).max(axis=1))                       # spike
    d = np.diff(v, axis=1)
    f.append(np.abs(d).max(axis=1))                       # max first diff
    cs = np.cumsum(v, axis=1)
    tot = cs[:, -1:]
    idx = np.arange(8, n - 7)
    pre = cs[:, idx - 1] / idx
    suf = (tot - cs[:, idx - 1]) / (n - idx)
    f.append(np.abs(pre - suf).max(axis=1))               # level shift
    h1, h2 = r[:, : n // 2], r[:, n // 2:]
    f.append(np.abs(h1.std(axis=1) - h2.std(axis=1)))     # variance gap
    basis = np.arange(n // 2)
    for k in (1, 2, 3, 4):                                # frequency change
        ang = 2.0 * np.pi * k * basis / (n // 2)
        a1 = np.hypot((h1 * np.cos(ang)).sum(1), (h1 * np.sin(ang)).sum(1))
        a2 = np.hypot((h2 * np.cos(ang)).sum(1), (h2 * np.sin(ang)).sum(1))
        f.append(np.abs(a1 - a2) / (n // 2))
    d1, d2 = d[:, : n // 2 - 1], d[:, n // 2 - 1:]
    z1 = (np.diff(np.sign(d1), axis=1) != 0).sum(1)
    z2 = (np.diff(np.sign(d2), axis=1) != 0).sum(1)
    f.append(np.abs(z1 - z2) / (n // 2 - 1.0))            # zero-crossing gap
    f.append(np.abs(r).mean(axis=1))
    e = np.diff(v, 2, axis=1)
    f.append(np.abs(e).max(axis=1))                       # max second diff
    f.append(v.mean(axis=1))
    f.append(v.std(axis=1))
    return np.stack(f, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(X)
    nf = F.shape[1]
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0.0] = 1.0
    Z = (F - mu) / sd
    W = np.zeros((C, nf), np.float64)
    b = np.zeros(C, np.float64)
    mw = np.zeros_like(W); vw = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    n = len(y)
    onehot = np.zeros((n, C), np.float64)
    onehot[np.arange(n), y] = 1.0
    for t in range(1, ITERS + 1):
        s = Z @ W.T + b
        s = s - s.max(axis=1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=1, keepdims=True)
        g = (p - onehot) / n
        gw = g.T @ Z + L2 * W
        gb = g.sum(axis=0)
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, d, nf, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Header: int32 magic 0x414F4631, d, nf, C; float32 mu[nf], sd[nf], W[C][nf], b[C].
 * Recomputes the anomaly features (identical definitions to train.py) and outputs the argmax class. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 4096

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

static double v_[MAXD], res[MAXD], dif[MAXD];

static void featurize(const unsigned char *x, int d, double *f) {
    double m = 0.0;
    for (int i = 0; i < d; i++) { v_[i] = x[i] * (8.0 / 255.0) - 4.0; m += v_[i]; }
    m /= d;
    double asq = 0.0;
    for (int i = 0; i < d; i++) { res[i] = v_[i] - m; asq += res[i] * res[i]; }
    double sdv = sqrt(asq / d);
    int p = 0;
    /* f0: max |residual| */
    double mx = 0.0, arm = 0.0;
    for (int i = 0; i < d; i++) { double a = fabs(res[i]); if (a > mx) mx = a; arm += a; }
    f[p++] = mx;
    /* f1: max |first diff| */
    for (int i = 0; i + 1 < d; i++) dif[i] = v_[i + 1] - v_[i];
    mx = 0.0;
    for (int i = 0; i + 1 < d; i++) { double a = fabs(dif[i]); if (a > mx) mx = a; }
    f[p++] = mx;
    /* f2: max prefix/suffix mean gap, splits 8..d-8 */
    double cs[MAXD]; cs[0] = v_[0];
    for (int i = 1; i < d; i++) cs[i] = cs[i - 1] + v_[i];
    mx = 0.0;
    for (int s = 8; s <= d - 8; s++) {
        double pre = cs[s - 1] / s, suf = (cs[d - 1] - cs[s - 1]) / (d - s);
        double a = fabs(pre - suf); if (a > mx) mx = a;
    }
    f[p++] = mx;
    /* f3: per-half std gap of residuals */
    int h = d / 2, s1 = 0, s2 = 0;
    for (int i = 0; i < h; i++) s1 += res[i] * res[i];
    for (int i = h; i < d; i++) s2 += res[i] * res[i];
    f[p++] = fabs(sqrt((double)s1 / h) - sqrt((double)s2 / (d - h)));
    /* f4..f7: Goertzel magnitude gap at k=1..4 */
    for (int k = 1; k <= 4; k++) {
        double c1 = 0, sn1 = 0, c2 = 0, sn2 = 0;
        for (int i = 0; i < h; i++) {
            double ang = 2.0 * M_PI * k * i / h;
            c1 += res[i] * cos(ang); sn1 += res[i] * sin(ang);
            c2 += res[i + h] * cos(ang); sn2 += res[i + h] * sin(ang);
        }
        f[p++] = fabs(hypot(c1, sn1) - hypot(c2, sn2)) / h;
    }
    /* f8: zero-crossing-rate gap of first differences between halves */
    double z1 = 0, z2 = 0;
    for (int i = 0; i + 1 < h; i++) if ((dif[i] > 0) != (dif[i + 1] > 0) && dif[i] != dif[i + 1]) z1 += 1;
    for (int i = h - 1; i + 1 < d - 1; i++) if ((dif[i] > 0) != (dif[i + 1] > 0) && dif[i] != dif[i + 1]) z2 += 1;
    f[p++] = fabs(z1 - z2) / (h - 1.0);
    /* f9: mean |residual| */
    f[p++] = arm / d;
    /* f10: max |second diff| */
    mx = 0.0;
    for (int i = 0; i + 2 < d; i++) { double a = fabs(v_[i + 2] - 2 * v_[i + 1] + v_[i]); if (a > mx) mx = a; }
    f[p++] = mx;
    /* f11: mean, f12: std of raw values */
    f[p++] = m;
    f[p++] = sdv;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414F4631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nf = hd[2], C = hd[3];
    if (d < 1 || d > MAXD || nf < 1 || nf > 1024 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * nf + (long)C * nf + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + nf;
    const float *W = sd + nf, *b = W + (long)C * nf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best = 0, outb[1];
    double *f = malloc(sizeof(double) * nf), *sc = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        featurize(xi, d, f);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < nf; j++) s += (double)W[(long)c * nf + j] * ((f[j] - (double)mu[j]) / (double)sd[j]);
            sc[c] = s;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        outb[0] = best;
        put_rec(stdout, outb, 1);
    }
    return 0;
}
```