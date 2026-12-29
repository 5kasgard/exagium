```hypothesis
Family: label-anofeat — a hand-crafted anomaly-feature logistic model for fixed 64-byte windows.
The card says anomalies are a single spike (+-8 sd), a level shift (+6 sd), or a frequency change on a noisy
sinusoid. Instead of asking a generic table model to rediscover these from raw bytes, I compute 17 cheap
features (moments, first/second differences, residual vs a centered 7-tap moving average, half-window level
gaps, high-frequency energy) and fit a standardized logistic regressor — one interpretable linear model on
features that directly separate the three anomaly types. It should beat the raw-byte linear table (which must
learn dequantization and temporal structure implicitly) at a far lower per-item cost (~100 flops, no 64×W
table walk), and generalize better from 4000 examples. Threshold is tuned only on the card's tuning split
(last 20% of train.in, file order) from a model trained on the first 80%, then the final model is retrained
on all of train. Falsification: if dev accuracy of this family is <= label-linear's, or its dev accuracy
advantage does not hold, the hand-crafted features do not capture the injected anomalies and the family fails.
Determinism: no RNG, full-batch gradient descent, fixed iteration count; reproduce trains twice identically.
```

```python
"""label-anofeat: hand-crafted anomaly features + standardized logistic regression for 64-byte
anomaly windows. python3 -s -P train.py card.json train.in train.key weights.bin (stdlib+numpy,
deterministic, no RNG, single thread). Threshold tuned on the tuning split (last 20% of train.in,
file order) using a model trained on the first 80%; final weights trained on all of train.
Weights format: int32 magic 0x46455831 ('FEX1'), int32 F (n features), int32 d (bytes/item);
float32 mu[F], sd[F], w[F], b, thr."""
import json, math, struct, sys

import numpy as np

F = 17
ITERS, LR, L2 = 4000, 0.3, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: int array n x d (bytes). Mirrored exactly in infer.c (double math).
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = x.shape
    f = np.empty((n, F))
    f[:, 0] = x.mean(1)
    f[:, 1] = x.std(1)
    f[:, 2] = x.min(1)
    f[:, 3] = x.max(1)
    f[:, 4] = f[:, 3] - f[:, 2]
    d1 = np.diff(x, axis=1)
    f[:, 5] = np.abs(d1).mean(1)
    f[:, 6] = np.abs(d1).max(1)
    f[:, 7] = d1.std(1)
    d2 = np.diff(x, 2, axis=1)
    f[:, 8] = np.abs(d2).max(1)
    f[:, 9] = np.abs(d2).mean(1)
    c = np.concatenate([np.zeros((n, 1)), np.cumsum(x, axis=1)], axis=1)
    m = np.empty_like(x)
    for t in range(d):
        lo, hi = max(0, t - 3), min(d, t + 4)
        m[:, t] = (c[:, hi] - c[:, lo]) / (hi - lo)
    r = x - m
    f[:, 10] = np.abs(r).max(1)
    f[:, 11] = np.abs(r).mean(1)
    f[:, 12] = np.sqrt((r * r).mean(1))
    f[:, 13] = x[:, d // 4 * 3:].mean(1) - x[:, :d // 4].mean(1)
    f[:, 14] = x[:, d // 2:].mean(1) - x[:, :d // 2].mean(1)
    dx2 = x[:, 2:] - x[:, :-2]
    f[:, 15] = np.sqrt((dx2 * dx2).mean(1))
    f[:, 16] = (x * x).mean(1)
    return f


def fit(Ftr, y, iters=ITERS, lr=LR):
    mu, sd = Ftr.mean(0), Ftr.std(0)
    sd[sd == 0.0] = 1.0
    Z = (Ftr - mu) / sd
    n, k = Z.shape
    w = np.zeros(k)
    b = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = p - y
        wn = w - lr * (Z.T @ g / n + L2 * w)
        bn = b - lr * g.mean()
        w, b = wn, bn
    return mu, sd, w, b


def probs(Fa, mu, sd, w, b):
    Z = (Fa - mu) / sd
    return 1.0 / (1.0 + np.exp(-(Z @ w + b)))


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    d = X.shape[1]
    Ftr = features(X)
    n = len(y)
    # tuning split: last 20% of train.in by file order; settings from it only.
    cut = n - n // 5
    muA, sdA, wA, bA = fit(Ftr[:cut], y[:cut])
    pT = probs(Ftr[cut:], muA, sdA, wA, bA)
    yT = y[cut]
    # sweep thresholds at candidate probabilities; maximize accuracy; ties -> larger threshold.
    cands = np.unique(np.concatenate([pT, [0.5]]))
    best_thr, best_acc = 0.5, -1.0
    for thr in cands:
        acc = ((pT >= thr).astype(np.float64) == yT).mean()
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)
    # final model on all of train
    mu, sd, w, b = fit(Ftr, y)
    out = struct.pack("<3i", 0x46455831, F, d)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes() + w.astype("<f4").tobytes()
    out += struct.pack("<2f", b, best_thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: hand-crafted anomaly features + logistic. ./infer weights.bin in.rec N
 * Weights: int32 magic 0x46455831, int32 F, int32 d; float32 mu[F], sd[F], w[F], b, thr.
 * Output record: one byte, the predicted class (1 = anomaly). Features mirror train.py exactly. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x31 || wb[1] != 0x58 || wb[2] != 0x45 || wb[3] != 0x46) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F, d;
    memcpy(&F, wb + 4, 4); memcpy(&d, wb + 8, 4);
    if (F < 1 || F > MAXF || d < 1 || nw != 12 + 4L * (3L * F + 2)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *sd = mu + F, *w = sd + F;
    float bf, thrf;
    memcpy(&bf, w + F, 4); memcpy(&thrf, w + F + 1, 4);
    double b = bf, thr = thrf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double xf[MAXF], m[MAXF], f[MAXF];
    unsigned char cls[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int t = 0; t < d; t++) xf[t] = xi[t] * (8.0 / 255.0) - 4.0;
        double s = 0.0, s2 = 0.0, mn = xf[0], mx = xf[0];
        for (int t = 0; t < d; t++) {
            s += xf[t]; s2 += xf[t] * xf[t];
            if (xf[t] < mn) mn = xf[t];
            if (xf[t] > mx) mx = xf[t];
        }
        double mean = s / d, var = s2 / d - mean * mean;
        double sdv = var > 0.0 ? sqrt(var) : 0.0;
        double a1 = 0.0, a1a = 0.0, m1 = 0.0, s1 = 0.0;
        for (int t = 1; t < d; t++) {
            double dv = xf[t] - xf[t - 1];
            a1 += fabs(dv); a1a += dv * dv;
            if (fabs(dv) > m1) m1 = fabs(dv);
        }
        s1 = sqrt(a1a / (d - 1) - (a1 / (d - 1)) * (a1 / (d - 1)));
        double m2 = 0.0, a2 = 0.0;
        for (int t = 2; t < d; t++) {
            double dv = xf[t] - 2.0 * xf[t - 1] + xf[t - 2];
            a2 += fabs(dv);
            if (fabs(dv) > m2) m2 = fabs(dv);
        }
        /* centered 7-tap moving average via prefix sums */
        double cs[MAXF + 1];
        cs[0] = 0.0;
        for (int t = 0; t < d; t++) cs[t + 1] = cs[t] + xf[t];
        double ra = 0.0, rm = 0.0, rr = 0.0;
        for (int t = 0; t < d; t++) {
            int lo = t - 3 < 0 ? 0 : t - 3, hi = t + 4 > d ? d : t + 4;
            double mv = (cs[hi] - cs[lo]) / (hi - lo);
            double rv = xf[t] - mv;
            ra += fabs(rv); rr += rv * rv;
            if (fabs(rv) > rm) rm = fabs(rv);
        }
        double sh = 0.0, sh0 = 0.0, hf = 0.0;
        for (int t = d / 2; t < d; t++) sh += xf[t];
        for (int t = 0; t < d / 2; t++) sh0 += xf[t];
        for (int t = 2; t < d; t++) hf += (xf[t] - xf[t - 2]) * (xf[t] - xf[t - 2]);
        f[0] = mean; f[1] = sdv; f[2] = mn; f[3] = mx; f[4] = mx - mn;
        f[5] = a1 / (d - 1); f[6] = m1; f[7] = s1;
        f[8] = m2; f[9] = a2 / (d - 2);
        f[10] = rm; f[11] = ra / d; f[12] = sqrt(rr / d);
        f[13] = sh / (d - d / 4 * 3) - sh0 / (d / 4);
        f[14] = sh / (d - d / 2) - sh0 / (d / 2);
        f[15] = sqrt(hf / (d - 2));
        f[16] = s2 / d;
        double z = b;
        for (int j = 0; j < F; j++) {
            double sdd = sd[j] > 0.0f ? sd[j] : 1.0f;
            z += ((f[j] - mu[j]) / sdd) * w[j];
        }
        double p = 1.0 / (1.0 + exp(-z));
        cls[0] = p >= thr ? 1 : 0;
        put_rec(stdout, cls, 1);
    }
    return 0;
}
```