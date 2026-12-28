```hypothesis
Family: label-statfeat — handcrafted time-series statistics (jump max/ratio, second-difference
max/RMS, dispersion, best-split level shift, half-window zero-crossing-rate change, range)
standardized and fed to a small L2 logistic model, with the decision threshold tuned on the
card's tuning split (last 20% of train.in by file order).
Why: the three injected anomaly types (point spike, level shift, frequency change) are exactly
what these statistics isolate — a spike dominates max |Δy|, a level shift dominates the best-split
Δmean, and a frequency change shows up in second-difference energy and half-window zero-crossing
rate — while a linear model on raw bytes must learn them from scratch. 8 features, so inference is
O(64) per item and training is seconds, deterministic by construction.
Falsified if: dev accuracy does not exceed label-linear's (majority floor ≈ 0.895), or matches it
without a clear per-item cost win.
```

```python
"""label-statfeat: statistical time-series features + L2 logistic for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features per window (raw byte units): f1 max|dy|, f2 mean|dy|, f3 max|d2y|, f4 rms(d2y),
f5 std(y), f6 best-split |mean(left)-mean(right)| (splits 8..56), f7 |zcr(first half)-zcr(second half)|
(zero crossings of y-mean), f8 max(y)-min(y). Standardized on train; logistic full-batch gradient
descent, fixed epochs. Threshold tuned on the last 20% of train.in (file order).
Weights: int32 magic 0x31534641, int32 F; float32 mu[F], sd[F], w[F], bias. Class 1 iff score > 0."""
import json, struct, sys

import numpy as np

F = 8
SEED, EPOCHS, LR, L2 = 1, 400, 0.5, 1e-3
MAGIC = 0x31534641


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n, d) uint8
    y = X.astype(np.float64)
    d1 = np.diff(y, axis=1)                      # (n, d-1)
    d2 = np.diff(y, 2, axis=1)                   # (n, d-2)
    f1 = np.abs(d1).max(axis=1)
    f2 = np.abs(d1).mean(axis=1)
    f3 = np.abs(d2).max(axis=1)
    f4 = np.sqrt((d2 * d2).mean(axis=1))
    f5 = y.std(axis=1)
    n, d = y.shape
    mu = y.mean(axis=1, keepdims=True)
    s = (y > mu)                                  # sign of y - mean
    zc = np.abs(np.diff(s.astype(np.int8), axis=1)).sum(axis=1)
    half = d // 2
    f7 = np.abs(zc[:, :half].sum(axis=1) - zc[:, half:].sum(axis=1)).astype(np.float64)
    best = np.zeros(n)
    csum = np.cumsum(y, axis=1)
    tot = csum[:, -1]
    for sp in range(8, d - 8):
        mL = csum[:, sp - 1] / sp
        mR = (tot - csum[:, sp - 1]) / (d - sp)
        best = np.maximum(best, np.abs(mL - mR))
    f6 = best
    f8 = y.max(axis=1) - y.min(axis=1)
    return np.stack([f1, f2, f3, f4, f5, f6, f7, f8], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    assert X.shape[1] == 64, "this family expects 64-sample windows"
    Fm = features(X)
    mu, sd = Fm.mean(0), Fm.std(0)
    sd[sd == 0] = 1.0
    Z = ((Fm - mu) / sd).astype(np.float64)
    w = np.zeros(F)
    b = 0.0
    for _ in range(EPOCHS):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) / n
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        w -= LR * gw
        b -= LR * gb
    score = Z @ w + b
    # tune the threshold on the tuning split: last 20% of train.in, file order
    ts = int(n * 0.8)
    st, yt = score[ts:], y[ts:]
    best_t, best_acc = 0.0, -1.0
    for t in np.linspace(st.min() - 1e-6, st.max() + 1e-6, 1001):
        acc = ((st > t).astype(np.int64) == yt).mean()
        if acc > best_acc:
            best_acc, best_t = acc, t
    bias = b - best_t  # class 1 iff w.z + bias > 0
    out = struct.pack("<2i", MAGIC, F)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", bias)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-statfeat infer: ./infer weights.bin in.rec N
 * Recomputes the 8 statistical features per 64-byte window exactly as train.py, standardizes with
 * stored mu/sd, scores with w and bias; output byte is 1 iff score > 0, else 0.
 * Weights: int32 magic 0x31534641, int32 F; float32 mu[F], sd[F], w[F], bias. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 64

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

static double y[MAXD], d1[MAXD], d2[MAXD], feat[8];

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x41 || wb[1] != 0x46 || wb[2] != 0x53 || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F;
    memcpy(&F, wb + 4, 4);
    if (F != 8 || nw != 8 + 4L * (3 * F + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + F, *w = sd + F;
    float bias;
    memcpy(&bias, w + F, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != MAXD) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, MAXD); return 3; }
        double sum = 0.0;
        for (int j = 0; j < MAXD; j++) { y[j] = xi[j]; sum += y[j]; }
        double mean = sum / MAXD;
        for (int j = 0; j < MAXD - 1; j++) d1[j] = y[j + 1] - y[j];
        for (int j = 0; j < MAXD - 2; j++) d2[j] = y[j + 2] - 2.0 * y[j + 1] + y[j];
        double f1 = 0, f2 = 0, f3 = 0, f4 = 0, f5 = 0, f8a = y[0], f8b = y[0];
        for (int j = 0; j < MAXD - 1; j++) {
            double a = fabs(d1[j]);
            if (a > f1) f1 = a;
            f2 += a;
        }
        f2 /= MAXD - 1;
        for (int j = 0; j < MAXD - 2; j++) {
            double a = fabs(d2[j]);
            if (a > f3) f3 = a;
            f4 += d2[j] * d2[j];
        }
        f4 = sqrt(f4 / (MAXD - 2));
        for (int j = 0; j < MAXD; j++) {
            double e = y[j] - mean;
            f5 += e * e;
            if (y[j] > f8a) f8a = y[j];
            if (y[j] < f8b) f8b = y[j];
        }
        f5 = sqrt(f5 / MAXD);
        double best = 0.0, csum = 0.0;
        for (int sp = 1; sp < MAXD; sp++) {
            csum += y[sp - 1];
            if (sp >= 8 && sp <= MAXD - 8) {
                double mL = csum / sp, mR = (sum - csum) / (MAXD - sp);
                double a = fabs(mL - mR);
                if (a > best) best = a;
            }
        }
        /* zero crossings of (y - mean) per half */
        int zc[2] = {0, 0};
        int prev = y[0] > mean;
        for (int j = 1; j < MAXD; j++) {
            int cur = y[j] > mean;
            if (cur != prev) zc[j >= MAXD / 2]++;
            prev = cur;
        }
        feat[0] = f1; feat[1] = f2; feat[2] = f3; feat[3] = f4;
        feat[4] = f5; feat[5] = best; feat[6] = fabs((double)(zc[0] - zc[1]));
        feat[7] = f8a - f8b;
        double s = bias;
        for (int j = 0; j < F; j++) s += w[j] * (float)((feat[j] - (double)mu[j]) / (double)sd[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```