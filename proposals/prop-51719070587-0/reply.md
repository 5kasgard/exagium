```hypothesis
Family: label-sigfeat — a small logistic model over hand-crafted signal-shape features of the 64-sample window
(difference statistics, second-difference spike counts at absolute and per-window-relative thresholds, half-window
mean/std contrasts, and half-window zero-crossing counts), computed in double precision by both train.py and infer.c.
Why it should do well: the three anomaly types (spike, level shift, frequency change) are exactly localized events in
derivative space — a spike is a huge second difference, a level shift is a sustained one-sided first difference plus a
half-mean jump, a frequency change alters zero-crossing rate and second-difference density — while label-linear must
learn them indirectly through per-byte tables. Accuracy should beat label-linear; class imbalance (≈10%) is handled by
a decision threshold tuned only on the tuning split (last 20% of train.in, file order), then the model is retrained on
all of train. Falsification: if dev accuracy of this family is ≤ label-linear's, the derivative/event features do not
capture the injected anomalies better than per-byte lookup tables, and the family should be dropped.
Cost: O(d) double arithmetic per item, far below 1k instructions/item, and weights are a few hundred bytes.
```

```python
"""label-sigfeat: logistic regression over hand-crafted signal features for fixed-size
ordinal windows (anomaly detection in 64-sample noisy sinusoids).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (computed in float64, identical arithmetic in infer.c):
  v = x*(8/255)-4 (dequantized); d1[j]=v[j+1]-v[j]; d2[j]=d1[j+1]-d1[j];
  f0 mean(v); f1 std(v); f2 mean(d1); f3 std(d1); f4 max|d1|;
  f5 mean(d2); f6 std(d2); f7 max|d2|; f8 count(|d2|>2); f9 count(|d2|>3*std(d2));
  f10 count(|d1|>2); f11 zc first half; f12 zc second half; f13 |f11-f12|;
  f14 mean(v[32:])-mean(v[:32]); f15 log((std(v[32:])+1e-3)/(std(v[:32])+1e-3)).
Weights file: int32 magic 0x31464753, int32 nf, float32 mu[nf], sd[nf], w[nf], b, thresh.
Threshold tuned on the tuning split (last 20% of train.in, file order), then retrained on all train."""
import json, math, struct, sys

import numpy as np

SEED, STEPS, LR, L2 = 1, 4000, 0.05, 1e-3
NF = 16


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = np.asarray(X, dtype=np.float64)
    v = X * (8.0 / 255.0) - 4.0
    d1 = np.diff(v, axis=1)
    d2 = np.diff(d1, axis=1)
    a1 = np.abs(d1)
    a2 = np.abs(d2)
    s2 = d2.std(axis=1)
    vm = v.mean(axis=1, keepdims=True)
    sgn = np.sign(v - vm)
    zc = (sgn[:, :-1] * sgn[:, 1:] < 0).astype(np.float64)
    zc1 = zc[:, :31].sum(axis=1)
    zc2 = zc[:, 31:].sum(axis=1)
    m1 = v[:, :32].mean(axis=1)
    m2 = v[:, 32:].mean(axis=1)
    s1 = v[:, :32].std(axis=1)
    s2h = v[:, 32:].std(axis=1)
    F = np.column_stack([
        v.mean(axis=1), v.std(axis=1), d1.mean(axis=1), d1.std(axis=1), a1.max(axis=1),
        d2.mean(axis=1), s2, a2.max(axis=1),
        (a2 > 2.0).sum(axis=1).astype(np.float64),
        (d2 > 3.0 * s2[:, None]).sum(axis=1).astype(np.float64),
        (a1 > 2.0).sum(axis=1).astype(np.float64),
        zc1, zc2, np.abs(zc1 - zc2),
        m2 - m1,
        np.log((s2h + 1e-3) / (s1 + 1e-3)),
    ])
    return F


def fit(F, y):
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0.0] = 1.0
    Z = (F - mu) / sd
    n = len(y)
    w = np.zeros(NF, np.float64)
    b = 0.0
    mw = np.zeros(NF); vw = np.zeros(NF); mb = 0.0; vb = 0.0
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = p - y
        gw = Z.T @ g / n + L2 * w
        gb = g.mean()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return mu, sd, w, b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    recs = records(sys.argv[2])
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = len(y)
    cut = n - n // 5  # tuning split: last 20%, file order
    F = feats(X)
    # 1) tune threshold on tuning split only
    mu, sd, w, b = fit(F[:cut], y[:cut])
    p = 1.0 / (1.0 + np.exp(-(np.clip((F[cut:] - mu) / sd, -30, 30) @ w + b)))
    best_t, best_acc = 0.5, -1.0
    for t in [i / 100.0 for i in range(5, 96, 5)]:
        acc = ((p > t).astype(np.float64) == y[cut:]).mean()
        if acc > best_acc:
            best_t, best_acc = t, acc
    # 2) retrain on all of train with the chosen threshold
    mu, sd, w, b = fit(F, y)
    out = struct.pack("<ii", 0x31464753, NF)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<ff", b, best_t)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfeat: ./infer weights.bin in.rec N
 * Reads N 64-byte records, prints N one-byte class labels (0/1).
 * Weights: int32 magic 0x31464753, int32 nf, float32 mu[nf], sd[nf], w[nf], float32 b, thresh. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 16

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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static double mean64(const double *v, int a, int b) {
    double s = 0; for (int i = a; i < b; i++) s += v[i];
    return s / (b - a);
}
static double std64(const double *v, int a, int b, double m) {
    double s = 0; for (int i = a; i < b; i++) { double t = v[i] - m; s += t * t; }
    return sqrt(s / (b - a));
}

static void features(const unsigned char *x, double *F) {
    double v[64], d1[63], d2[62];
    for (int j = 0; j < 64; j++) v[j] = x[j] * (8.0 / 255.0) - 4.0;
    for (int j = 0; j < 63; j++) d1[j] = v[j + 1] - v[j];
    for (int j = 0; j < 62; j++) d2[j] = d1[j + 1] - d1[j];
    double mv = mean64(v, 0, 64), sv = std64(v, 0, 64, mv);
    double m1 = mean64(d1, 0, 63), s1 = std64(d1, 0, 63, m1);
    double m2 = mean64(d2, 0, 62), s2 = std64(d2, 0, 62, m2);
    double a1max = 0, a2max = 0; int c2abs = 0, c2rel = 0, c1abs = 0;
    for (int j = 0; j < 63; j++) { double a = fabs(d1[j]); if (a > a1max) a1max = a; if (a > 2.0) c1abs++; }
    for (int j = 0; j < 62; j++) { double a = fabs(d2[j]); if (a > a2max) a2max = a; if (a > 2.0) c2abs++; if (d2[j] > 3.0 * s2) c2rel++; }
    double sgn[64];
    for (int j = 0; j < 64; j++) sgn[j] = (v[j] - mv > 0) - (v[j] - mv < 0);
    int zc1 = 0, zc2 = 0;
    for (int j = 0; j < 63; j++) if (sgn[j] * sgn[j + 1] < 0) { if (j < 31) zc1++; else zc2++; }
    double mh1 = mean64(v, 0, 32), mh2 = mean64(v, 32, 64);
    double sh1 = std64(v, 0, 32, mh1), sh2 = std64(v, 32, 64, mh2);
    F[0] = mv;  F[1] = sv;  F[2] = m1; F[3] = s1; F[4] = a1max;
    F[5] = m2;  F[6] = s2;  F[7] = a2max; F[8] = (double)c2abs; F[9] = (double)c2rel;
    F[10] = (double)c1abs; F[11] = (double)zc1; F[12] = (double)zc2; F[13] = (double)(zc1 > zc2 ? zc1 - zc2 : zc2 - zc1);
    F[14] = mh2 - mh1;
    F[15] = log((sh2 + 1e-3) / (sh1 + 1e-3));
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x53 || wb[1] != 0x47 || wb[2] != 0x46 || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    if (nf != NF || nw != 8L + 4L * (3L * nf + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + nf, *w = sd + nf;
    float b, thr;
    memcpy(&b, w + nf, 4); memcpy(&thr, w + nf + 1, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, F);
        double z = b;
        for (int j = 0; j < NF; j++) {
            double s = (double)sd[j]; if (s == 0.0) s = 1.0;
            double q = (F[j] - (double)mu[j]) / s;
            if (q > 30.0) q = 30.0; if (q < -30.0) q = -30.0;
            z += (double)w[j] * q;
        }
        double p = 1.0 / (1.0 + exp(-z));
        unsigned char out = p > (double)thr ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```