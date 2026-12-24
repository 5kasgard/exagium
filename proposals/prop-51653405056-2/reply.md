```hypothesis
Family: anomaly-features + linear head ("label-anostat"). The three injected anomaly types (spike, level
shift, frequency change) are each captured by simple robust statistics of the dequantized 64-sample window:
max/mean/std of first differences and their exceedance counts (spike), half-window mean gap (level shift),
first/second-difference energy ratio and autocorrelation at lags 1 and 4, max residual from a 5-point moving
mean (frequency change). A standardized logistic head over 16 such features should beat label-linear, which
must learn these statistics implicitly from 64*256 table entries with only ~4000 examples. Failure mode: if
dev accuracy <= label-linear's or the majority floor (~0.895/0.9), the engineered features do not separate
the injected anomalies better than raw-pixel tables, and the family should be dropped.
```

```python
"""label-anostat: 16 engineered robust-statistics features per 64-byte window + standardized logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 7, single thread)
Weights: magic "ANF1", int32 nF, float32 mu[nF], sd[nF], w[nF], bias. infer.c recomputes the same features."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 7, 0.05, 1e-3, 128, 300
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
    n = v.shape[0]
    d = np.diff(v, axis=1)                      # (n,63)
    d2 = np.diff(d, axis=1)                     # (n,62)
    F = np.empty((n, NF), dtype=np.float64)
    F[:, 0] = v.mean(1)
    F[:, 1] = v.std(1) + 1e-9
    F[:, 2] = v.min(1)
    F[:, 3] = v.max(1)
    F[:, 4] = F[:, 3] - F[:, 2]
    F[:, 5] = np.abs(d).max(1)
    F[:, 6] = np.abs(d).mean(1)
    F[:, 7] = d.std(1) + 1e-9
    F[:, 8] = F[:, 7] / F[:, 1]
    F[:, 9] = np.abs(v[:, 32:].mean(1) - v[:, :32].mean(1))
    # 5-point moving mean residual (clamped edges)
    pad = np.pad(v, ((0, 0), (2, 2)), mode="edge")
    sm = (pad[:, :-4] + pad[:, 1:-3] + pad[:, 2:-2] + pad[:, 3:-1] + pad[:, 4:]) / 5.0
    r = np.abs(v - sm)
    F[:, 10] = r.max(1)
    F[:, 11] = (r > 3.0).sum(1)
    vc = v - F[:, 0, None]
    den = (vc * vc).sum(1) + 1e-12
    F[:, 12] = (vc[:, :-1] * vc[:, 1:]).sum(1) / den
    F[:, 13] = (vc[:, :-4] * vc[:, 4:]).sum(1) / den
    F[:, 14] = (np.abs(d) > 2.0).sum(1)
    F[:, 15] = np.abs(d2).max(1)
    return F


def train_logistic(Z, y, seed):
    rng = np.random.default_rng(seed)
    n, k = Z.shape
    W = np.zeros(k, np.float64)
    b = 0.0
    mw = np.zeros(k); vw = np.zeros(k); mb = 0.0; vb = 0.0
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx].astype(np.float64)
            p = 1.0 / (1.0 + np.exp(-(z @ W + b)))
            g = p - yy
            gw = z.T @ g / len(yy) + L2 * W
            gb = g.mean()
            t += 1
            mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            W -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(X)
    n = len(y)
    mu, sd = F.mean(0), F.std(0) + 1e-9
    Z = (F - mu) / sd
    ntr = n - n // 5  # tune on last 20% in file order
    Wt, bt = train_logistic(Z[:ntr], y[:ntr], SEED)
    sc_t = Z[ntr:] @ Wt + bt
    best_t, best_acc = 0.0, -1.0
    for thr in np.linspace(-2.0, 2.0, 81):
        acc = ((sc_t > thr).astype(np.int64) == y[ntr:]).mean()
        if acc > best_acc:
            best_acc, best_t = acc, thr
    W, b = train_logistic(Z, y, SEED)
    b = b - best_t  # fold decision threshold into the bias
    out = struct.pack("<4si", 0x31464E41, NF)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anostat inference: ./infer weights.bin in.rec N
 * Recomputes the 16 anomaly features (must match train.py's feats()) and applies a standardized
 * linear score. Weights: magic "ANF1", int32 nF, f32 mu[nF], sd[nF], w[nF], bias. Output: 1 byte class. */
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

static void features(const unsigned char *xi, int d, double *F) {
    double v[4096];
    for (int i = 0; i < d; i++) v[i] = xi[i] * (8.0 / 255.0) - 4.0;
    double mean = 0, mn = v[0], mx = v[0];
    for (int i = 0; i < d; i++) { mean += v[i]; if (v[i] < mn) mn = v[i]; if (v[i] > mx) mx = v[i]; }
    mean /= d;
    double var = 0;
    for (int i = 0; i < d; i++) { double e = v[i] - mean; var += e * e; }
    var /= d;
    double sd = sqrt(var) + 1e-9;
    double dmax = 0, dsum = 0, dvar = 0, dcnt = 0;
    int nd = d - 1;
    for (int i = 0; i < nd; i++) {
        double di = v[i + 1] - v[i], a = fabs(di);
        if (a > dmax) dmax = a;
        dsum += a; dvar += di * di;
        if (a > 2.0) dcnt += 1.0;
    }
    dvar /= nd;
    double dmean = dsum / nd, dstd = sqrt(dvar) + 1e-9;
    double d2max = 0;
    for (int i = 0; i < d - 2; i++) {
        double a = fabs(v[i + 2] - 2.0 * v[i + 1] + v[i]);
        if (a > d2max) d2max = a;
    }
    double m1 = 0, m2 = 0;
    for (int i = 0; i < d / 2; i++) { m1 += v[i]; m2 += v[i + d / 2]; }
    double shift = fabs(m2 / (d / 2) - m1 / (d / 2));
    double sm[4096];
    for (int i = 0; i < d; i++) {
        int a = i - 2 < 0 ? 0 : i - 2, b = i + 2 > d - 1 ? d - 1 : i + 2;
        double s = 0; int c = 0;
        for (int j = a; j <= b; j++) { s += v[j]; c++; }
        sm[i] = s / c;
    }
    double rmax = 0, rcnt = 0;
    for (int i = 0; i < d; i++) {
        double r = fabs(v[i] - sm[i]);
        if (r > rmax) rmax = r;
        if (r > 3.0) rcnt += 1.0;
    }
    double den = var * d + 1e-12, a1 = 0, a4 = 0;
    for (int i = 0; i < d - 1; i++) a1 += (v[i] - mean) * (v[i + 1] - mean);
    for (int i = 0; i < d - 4; i++) a4 += (v[i] - mean) * (v[i + 4] - mean);
    F[0] = mean; F[1] = sd; F[2] = mn; F[3] = mx; F[4] = mx - mn;
    F[5] = dmax; F[6] = dmean; F[7] = dstd; F[8] = dstd / sd; F[9] = shift;
    F[10] = rmax; F[11] = rcnt; F[12] = a1 / den; F[13] = a4 / den;
    F[14] = dcnt; F[15] = d2max;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 + 4L * NF * 3 + 4 || memcmp(wb, "ANF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    if (nf != NF || nw != 8 + 4L * NF * 3 + 4) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + NF, *w = sd + NF;
    float bias; memcpy(&bias, wb + 8 + 4L * NF * 3, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != NF * 4 && (int)k < 2) { fprintf(stderr, "bad item %ld\n", i); return 3; }
        features(xi, (int)k, F);
        double s = bias;
        for (int j = 0; j < NF; j++) s += w[j] * ((F[j] - mu[j]) / sd[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```