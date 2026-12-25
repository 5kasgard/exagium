```hypothesis
Family: label-featlog — logistic regression on ~12 handcrafted time-series anomaly features (raw moments, first/second-difference stats, half-split mean and slope-energy ratios to catch level shifts and frequency changes, running-median residual to catch spikes), standardized, trained with Adam; decision threshold tuned on the last 20% of train.in.
Why: the anomalies are simple, structured corruptions of a smooth sinusoid; per-byte table models (label-linear) must waste capacity learning the smoothness prior, while these features expose spikes (max |d2|), level shifts (half-mean gap), and frequency changes (d1/d2 energy ratio between halves) directly. A small linear model on them should beat the table linear model on dev accuracy at far lower per-item cost (O(d) scalar ops, no 64x256 table lookups).
Falsifier: if dev accuracy of featlog is <= label-linear, the feature set is missing what distinguishes the anomaly types, and the family should be dropped.
```

```python
"""label-featlog: logistic regression on handcrafted time-series anomaly features.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features per 64-sample window (values x = byte/255*8-4): mean, std, max-mean, mean-min,
mean|d1|, max|d1|, mean|d2|, max|d2|, |mean(half2)-mean(half1)|,
log-ratio of mean|d1| and mean|d2| between halves, max |x - running median(5)|.
Logistic head, Adam lr 3e-3, L2 1e-4, batch 64, 200 epochs. Threshold tuned on the last 20%
of train.in (file order) on a first-80% model, then retrained on all data with that threshold.
Weights format: int32 magic 0x464C4631, int32 D; float32 mu[D], sd[D], w[D], b, thr."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 3e-3, 1e-4, 64, 200
D = 12
MAGIC = 0x464C4631


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = np.asarray(X, dtype=np.float64)
    v = X / 255.0 * 8.0 - 4.0
    n, d = v.shape
    d1 = np.abs(np.diff(v, axis=1))
    d2 = np.abs(np.diff(v, 2, axis=1))
    h = d // 2
    m1, m2 = v[:, :h].mean(1), v[:, h:].mean(1)
    s1 = d1[:, :h - 1].mean(1) if h > 1 else d1.mean(1)
    s2 = d1[:, h - 1:].mean(1)
    g1 = d2[:, :h - 1].mean(1) if h > 1 else d2.mean(1)
    g2 = d2[:, h - 1:].mean(1)
    med = np.empty((n, d))
    for o in range(-2, 3):
        med += np.roll(v, o, axis=1)
    med /= 5.0
    med[:, :2] = med[:, 2][:, None]; med[:, -2:] = med[:, -3][:, None]
    F = np.column_stack([
        v.mean(1), v.std(1), v.max(1) - v.mean(1), v.mean(1) - v.min(1),
        d1.mean(1), d1.max(1), d2.mean(1), d2.max(1), np.abs(m2 - m1),
        np.log((s2 + 1e-3) / (s1 + 1e-3)), np.log((g2 + 1e-3) / (g1 + 1e-3)),
        np.abs(v - med).max(1),
    ])
    return F


def train_logreg(F, y, mu, sd):
    Z = ((F - mu) / sd).astype(np.float64)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    w = np.zeros(k); b = 0.0
    mw = np.zeros(k); vw = np.zeros(k); mb = 0.0; vb = 0.0
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx].astype(np.float64)
            p = 1.0 / (1.0 + np.exp(-(z @ w + b)))
            gz = (p - yy) / len(yy)
            gw = z.T @ gz + L2 * w
            gb = gz.sum()
            t += 1
            mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(X)
    n = len(y)
    ntr = n * 4 // 5
    mu = F[:ntr].mean(0)
    sd = F[:ntr].std(0); sd[sd == 0] = 1.0
    w, b = train_logreg(F[:ntr], y[:ntr], mu, sd)
    pv = 1.0 / (1.0 + np.exp(-(F[ntr:] - mu) / sd @ w + b))
    best_thr, best_acc = 0.5, -1.0
    for thr in np.arange(0.20, 0.81, 0.01):
        acc = ((pv > thr).astype(np.int64) == y[ntr:]).mean()
        if acc > best_acc + 1e-12:
            best_acc, best_thr = acc, float(thr)
    mu = F.mean(0)
    sd = F.std(0); sd[sd == 0] = 1.0
    w, b = train_logreg(F, y, mu, sd)
    out = struct.pack("<ii", MAGIC, D)
    out += np.concatenate([mu, sd, w, [b, best_thr]]).astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog: ./infer weights.bin in.rec N
 * Features per 64-byte window must match train.py exactly; output byte is 1 if p > threshold.
 * Weights: int32 magic 0x464C4631, int32 D; float64 mu[D], sd[D], w[D], b, thr. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 12
#define MAGIC 0x464C4631

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void feats(const unsigned char *xb, double *F) {
    double v[64];
    for (int i = 0; i < 64; i++) v[i] = xb[i] / 255.0 * 8.0 - 4.0;
    double mean = 0, m2 = 0;
    for (int i = 0; i < 64; i++) mean += v[i];
    mean /= 64.0;
    for (int i = 0; i < 64; i++) m2 += (v[i] - mean) * (v[i] - mean);
    double sd = sqrt(m2 / 64.0);
    double mx = v[0], mn = v[0];
    for (int i = 1; i < 64; i++) { if (v[i] > mx) mx = v[i]; if (v[i] < mn) mn = v[i]; }
    double a1 = 0, x1 = 0, a2 = 0, x2 = 0;
    for (int i = 0; i < 63; i++) {
        double d = fabs(v[i + 1] - v[i]);
        a1 += d; if (d > x1) x1 = d;
    }
    a1 /= 63.0;
    for (int i = 0; i < 62; i++) {
        double d = fabs(v[i + 2] - 2 * v[i + 1] + v[i]);
        a2 += d; if (d > x2) x2 = d;
    }
    a2 /= 62.0;
    double m1h = 0, m2h = 0, s1 = 0, s2 = 0, g1 = 0, g2 = 0;
    for (int i = 0; i < 32; i++) m1h += v[i];
    m1h /= 32.0;
    for (int i = 32; i < 64; i++) m2h += v[i];
    m2h /= 32.0;
    for (int i = 0; i < 31; i++) s1 += fabs(v[i + 1] - v[i]);
    s1 /= 31.0;
    for (int i = 31; i < 63; i++) s2 += fabs(v[i + 1] - v[i]);
    s2 /= 32.0;
    for (int i = 0; i < 30; i++) g1 += fabs(v[i + 2] - 2 * v[i + 1] + v[i]);
    g1 /= 30.0;
    for (int i = 30; i < 62; i++) g2 += fabs(v[i + 2] - 2 * v[i + 1] + v[i]);
    g2 /= 32.0;
    double medres = 0;
    for (int i = 0; i < 64; i++) {
        double w[5];
        for (int o = -2; o <= 2; o++) {
            int j = i + o; if (j < 0) j = 0; if (j > 63) j = 63;
            w[o + 2] = v[j];
        }
        for (int a = 1; a < 5; a++) { double key = w[a]; int b = a - 1;
            while (b >= 0 && w[b] > key) { w[b + 1] = w[b]; b--; } w[b + 1] = key; }
        double r = fabs(v[i] - w[2]);
        if (r > medres) medres = r;
    }
    F[0] = mean; F[1] = sd; F[2] = mx - mean; F[3] = mean - mn;
    F[4] = a1; F[5] = x1; F[6] = a2; F[7] = x2; F[8] = fabs(m2h - m1h);
    F[9] = log((s2 + 1e-3) / (s1 + 1e-3));
    F[10] = log((g2 + 1e-3) / (g1 + 1e-3));
    F[11] = medres;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t magic, dd;
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&magic, wb, 4); memcpy(&dd, wb + 4, 4);
    if (magic != MAGIC || dd != D || nw != 8 + sizeof(double) * (3 * D + 2)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 8), *sd = mu + D, *w = sd + D;
    double bias = w[D], thr = w[D + 1];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[D];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        feats(x + pos + 4, F);
        pos += 4 + k;
        double z = bias;
        for (int j = 0; j < D; j++) z += w[j] * ((F[j] - mu[j]) / sd[j]);
        double p = 1.0 / (1.0 + exp(-z));
        unsigned char out = p > thr ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```