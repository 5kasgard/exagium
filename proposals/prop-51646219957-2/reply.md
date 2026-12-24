```hypothesis
Family: "label-resid" — hand-crafted smoothness/residual features + logistic regression (a feature-engineering
family, distinct from table/GBDT/kNN/n-gram/WiSARD families). Each 64-byte window is decoded to floats
(v = x*8/255 - 4), detrended by a width-5 moving average, and summarized by 12 statistics: residual
energy/std/max/min/mean-abs/mean, first-difference mean-abs/max/energy, second-difference mean-abs/max and
top-3 |d2| sum. Smooth sinusoids give tiny residuals; an injected spike gives an extreme |d2| pair, a level
shift a large mean residual plus a double step in d2, and a frequency change raises global d1/d2 energy —
so a linear separator on these features should separate the 10% anomalous windows far better than the raw
byte tables that label-linear sees (it must rediscover smoothness from scratch). Cost is ~O(64) ops/item,
cheaper than the table dot product. Failure signature: dev accuracy at or below label-linear's (i.e. near the
89.5% majority floor, <~95%), meaning the three anomaly types are not captured by these statistics.
```

```python
"""label-resid: smoothness/residual features + logistic regression for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG needed)
Decode bytes to v = x*8/255 - 4; smooth with a width-5 moving average (edge-clamped indices);
features from residual r = v - smooth, first diff d1, second diff d2 (see FEATURES). Standardize
features with training mean/std, fit binary logistic regression with full-batch Adam.
Weights file: int32 magic 0x52455331, int32 nf, then float64 mu[nf], sd[nf], w[nf], b (all little-endian)."""
import json, struct, sys

import numpy as np

MAGIC = 0x52455331
D, W = 5, 64                      # smoothing half-width 2 (window 5), record length
ITERS, LR, L2 = 4000, 0.1, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def smooth(V):
    S = np.zeros_like(V)
    for off in range(-2, 3):
        idx = np.clip(np.arange(W) + off, 0, W - 1)
        S += V[:, idx]
    return S / W


def features(V):
    r = V - smooth(V)
    d1 = np.diff(V, axis=1)
    d2 = np.diff(V, 2, axis=1)
    ad1, ad2 = np.abs(d1), np.abs(d2)
    top3 = np.sort(ad2, axis=1)[:, -3:].sum(axis=1)
    F = np.column_stack([
        (r * r).mean(1), np.sqrt((r * r).mean(1)),
        r.max(1), r.min(1), np.abs(r).mean(1), r.mean(1),
        np.abs(ad1).mean(1), ad1.max(1), (d1 * d1).mean(1),
        ad2.mean(1), ad2.max(1), top3,
    ])
    return F


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, W)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    V = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    F = features(V)
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = np.column_stack([(F - mu) / sd, np.ones(len(F))])
    nf = Z.shape[1] - 1
    w = np.zeros(nf + 1)                      # [weights..., bias]; bias unregularized
    m = np.zeros(nf + 1); v2 = np.zeros(nf + 1)
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -60, 60)))
        g = Z.T @ (p - y) / len(y)
        g[:nf] += L2 * w[:nf]
        m = 0.9 * m + 0.1 * g
        v2 = 0.999 * v2 + 0.001 * g * g
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v2 / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<ii", MAGIC, nf)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += w[:nf].astype("<f8").tobytes() + struct.pack("<d", w[nf])
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid inference: ./infer weights.bin in.rec N
 * Recomputes the 12 residual/smoothness features per 64-byte record (identical to train.py:
 * v = x*8/255 - 4, width-5 moving average with edge-clamped indices), standardizes with stored
 * mean/std, applies logistic weights; output record = one byte, 1 if p > 0.5.
 * Weights: int32 magic 0x52455331, int32 nf, float64 mu[nf], sd[nf], w[nf], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define W 64

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); }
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

static double v_[W], sm[W], r[W], d1[W - 1], d2[W - 2];

static void feats(const unsigned char *x, double *F) {
    for (int t = 0; t < W; t++) v_[t] = x[t] * 8.0 / 255.0 - 4.0;
    for (int t = 0; t < W; t++) {
        double s = 0;
        for (int off = -2; off <= 2; off++) {
            int j = t + off; if (j < 0) j = 0; if (j > W - 1) j = W - 1;
            s += v_[j];
        }
        sm[t] = s / 5.0; r[t] = v_[t] - sm[t];
    }
    for (int t = 0; t < W - 1; t++) d1[t] = v_[t + 1] - v_[t];
    for (int t = 0; t < W - 2; t++) d2[t] = v_[t + 2] - 2.0 * v_[t + 1] + v_[t];
    double sr2 = 0, sarm = 0, sr = 0, maxr = r[0], minr = r[0];
    for (int t = 0; t < W; t++) {
        sr2 += r[t] * r[t]; sarm += fabs(r[t]); sr += r[t];
        if (r[t] > maxr) maxr = r[t];
        if (r[t] < minr) minr = r[t];
    }
    sr2 /= W; sarm /= W; sr /= W;
    double sa1 = 0, sd1 = 0, maxa1 = 0;
    for (int t = 0; t < W - 1; t++) {
        double a = fabs(d1[t]); sa1 += a; sd1 += d1[t] * d1[t];
        if (a > maxa1) maxa1 = a;
    }
    sa1 /= W - 1; sd1 /= W - 1;
    double sa2 = 0, maxa2 = 0;
    double m1 = 0, m2 = 0, m3 = 0; /* top three |d2| */
    for (int t = 0; t < W - 2; t++) {
        double a = fabs(d2[t]); sa2 += a;
        if (a > maxa2) maxa2 = a;
        if (a > m1) { m3 = m2; m2 = m1; m1 = a; }
        else if (a > m2) { m3 = m2; m2 = a; }
        else if (a > m3) { m3 = a; }
    }
    sa2 /= W - 2;
    F[0] = sr2; F[1] = sqrt(sr2); F[2] = maxr; F[3] = minr; F[4] = sarm; F[5] = sr;
    F[6] = sa1; F[7] = maxa1; F[8] = sd1; F[9] = sa2; F[10] = maxa2; F[11] = m1 + m2 + m3;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != 0x52455331 || nf != 12) { fprintf(stderr, "bad weights\n"); return 3; }
    if (nw != 8 + 8L * (3L * nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 8), *sd = mu + nf,
                 *w = sd + nf, *bias = w + nf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[12];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != W) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, W); return 3; }
        feats(xi, F);
        double z = *bias;
        for (int j = 0; j < nf; j++) z += w[j] * ((F[j] - mu[j]) / sd[j]);
        unsigned char out = z > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```