```hypothesis
Family: anomfeat-logistic — hand-crafted anomaly features (mean/max first difference, max second difference, best-split level shift, deviation from median, global std, half-window zero-crossing-rate change) followed by a weighted logistic regression with the decision threshold tuned on the card's tuning split.
Why: the three anomaly types (spike, level shift, frequency change) each have a nearly linear signature in these features (spike → f2/f3/f5, level shift → f4, frequency change → f7), so a 7-feature linear model should approach the 0.975–0.98 range of feat-mlp/anomfeat while inference is ~2 µs/item (a few hundred instructions), far cheaper than any point on the current front except dtree, which is much less accurate.
Falsifier: if tuning-split accuracy of the trained features stays near the 0.905 majority floor (features not separating classes), the family fails; if dev accuracy is below label-linear (~0.9595) it does not earn a slot.
Cost target: under 1000 instructions per item at >= 0.96 dev accuracy.
```
```python
"""anomfeat-logistic: hand-crafted anomaly features + threshold-tuned logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features per 64-byte window (bytes mapped back to x = b*8/255 - 4):
  0 mean |dx|  1 max |dx|  2 max |d2x|  3 max best-split level shift  4 max |x - median|
  5 std(x)  6 |zero-crossings(second half) - zero-crossings(first half)|
Weighted logistic regression (full-batch GD, pos weight 9), threshold chosen on the tuning
split (last 20% of train.in, file order) to maximize accuracy; then retrained on all of train.
weights.bin: int32 magic 0x31464E41, int32 nf, float32 mu[nf], sd[nf], w[nf], thr."""
import json, struct, sys

import numpy as np

SEED = 1
POSW, LR, L2, ITERS = 9.0, 0.5, 1e-3, 4000
MAGIC = 0x31464E41


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    d = np.diff(x, axis=1)
    dd = np.diff(d, axis=1)
    f0 = np.abs(d).mean(axis=1)
    f1 = np.abs(d).max(axis=1)
    f2 = np.abs(dd).max(axis=1)
    cs = np.cumsum(x, axis=1)
    tot = cs[:, -1]
    js = np.arange(8, 57)
    before = cs[:, js - 1] / js
    after = (tot[:, None] - cs[:, js - 1]) / (64 - js)
    f3 = np.abs(after - before).max(axis=1)
    med = np.median(x, axis=1, keepdims=True)
    f4 = np.abs(x - med).max(axis=1)
    f5 = x.std(axis=1)
    up = (x > med).astype(np.int8)
    zc = np.abs(np.diff(up, axis=1))
    f6 = np.abs(zc[:, 32:].sum(axis=1) - zc[:, :31].sum(axis=1)).astype(np.float64)
    return np.stack([f0, f1, f2, f3, f4, f5, f6], axis=1)


def fit(F, y, mu, sd):
    Z = (F - mu) / sd
    n = Z.shape[0]
    w = np.zeros(F.shape[1])
    b = 0.0
    sw = np.where(y == 1, POSW, 1.0)
    for _ in range(ITERS):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) * sw
        gw = Z.T @ g / sw.sum() + L2 * w
        gb = g.sum() / sw.sum()
        w -= LR * gw
        b -= LR * gb
    return w


def scores(F, mu, sd, w):
    return ((F - mu) / sd) @ w


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    n = X.shape[0]
    cut = n - n // 5  # tuning split: last 20%, file order
    Ftr, ytr, Ftu, ytu = F[:cut], y[:cut], F[cut:], y[cut:]
    mu = Ftr.mean(axis=0)
    sd = Ftr.std(axis=0)
    sd[sd < 1e-9] = 1.0
    w = fit(Ftr, ytr, mu, sd)
    st = scores(Ftu, mu, sd, w)
    # tune threshold on tuning split: maximize accuracy, ties -> largest threshold (fewer positives)
    cands = np.unique(st)
    thrs = np.concatenate([[cands[0] - 1.0], (cands[:-1] + cands[1:]) / 2.0, [cands[-1] + 1.0]])
    accs = [((st > t).astype(np.int64) == ytu.astype(np.int64)).mean() for t in thrs]
    best = int(np.argmax(accs[::-1]))  # argmax over reversed -> last (largest) tie wins
    thr = float(thrs[len(thrs) - 1 - best])
    # retrain on all of train with the same hyperparameters; keep the tuned threshold
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-9] = 1.0
    w = fit(F, y, mu, sd)
    out = struct.pack("<ii", MAGIC, F.shape[1])
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += w.astype("<f8").tobytes() + struct.pack("<d", thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* anomfeat-logistic: ./infer weights.bin in.rec N
 * Recomputes the 7 hand-crafted features per 64-byte window and applies a thresholded
 * linear score. Weights: int32 magic 0x31464E41, int32 nf, float64 mu[nf], sd[nf], w[nf], thr. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 7
#define MAGIC 0x31464E41

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b || fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void features(const unsigned char *xi, double *f) {
    double x[64];
    for (int i = 0; i < 64; i++) x[i] = xi[i] * 8.0 / 255.0 - 4.0;
    double s0 = 0, m1 = 0, m2 = 0;
    for (int i = 0; i < 63; i++) {
        double d = x[i + 1] - x[i], ad = fabs(d);
        s0 += ad; if (ad > m1) m1 = ad;
    }
    for (int i = 0; i < 62; i++) {
        double a = fabs(x[i + 2] - 2 * x[i + 1] + x[i]);
        if (a > m2) m2 = a;
    }
    f[0] = s0 / 63.0; f[1] = m1; f[2] = m2;
    double tot = 0, cs[64];
    for (int i = 0; i < 64; i++) { tot += x[i]; cs[i] = tot; }
    double f3 = 0;
    for (int j = 8; j <= 56; j++) {
        double before = cs[j - 1] / j;
        double after = (tot - cs[j - 1]) / (64 - j);
        double a = fabs(after - before);
        if (a > f3) f3 = a;
    }
    f[3] = f3;
    double xs[64];
    memcpy(xs, x, sizeof xs);
    qsort(xs, 64, sizeof(double), cmpd);
    double med = 0.5 * (xs[31] + xs[32]);
    double f4 = 0, mean = tot / 64.0, var = 0;
    for (int i = 0; i < 64; i++) {
        double a = fabs(x[i] - med);
        if (a > f4) f4 = a;
        var += (x[i] - mean) * (x[i] - mean);
    }
    f[4] = f4; f[5] = sqrt(var / 64.0);
    int z1 = 0, z2 = 0;
    for (int i = 1; i < 32; i++) if ((x[i] > med) != (x[i - 1] > med)) z1++;
    for (int i = 33; i < 64; i++) if ((x[i] > med) != (x[i - 1] > med)) z2++;
    f[6] = z2 > z1 ? z2 - z1 : z1 - z2;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw != 8 + NF * 16) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t magic; int32_t nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != MAGIC || nf != NF) { fprintf(stderr, "bad weights\n"); return 3; }
    const double *mu = (const double *)(wb + 8);
    const double *sd = mu + NF;
    const double *w = sd + NF;
    double thr;
    memcpy(&thr, w + NF, 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF], s = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, f);
        s = 0;
        for (int j = 0; j < NF; j++) s += w[j] * ((f[j] - mu[j]) / sd[j]);
        unsigned char out = s > thr ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```