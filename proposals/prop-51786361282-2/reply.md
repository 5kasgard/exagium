```hypothesis
Family: label-statlog — engineered anomaly-statistics features (spike/level-shift/frequency-change detectors computed from the decoded 64-sample window) + balanced logistic regression trained full-batch in numpy.
Why: the card says anomalies are exactly three injection types (point spike ±8sd, level shift +6sd, frequency change), so detectors matched to those mechanisms (max |x−mean|, best-split mean gap, best-split log-variance ratio of x and of the second difference) should separate classes far better than a per-byte linear table, which must learn these statistics implicitly. Full-batch Adam is fully deterministic (no shuffling seed), cheap (4000×10 features), and inference is ~10 float64 features + a dot product, far under label-linear's 64×256 table lookups.
Falsification: if dev accuracy of the statlog family does not exceed label-linear (or clearly cost less at equal accuracy), the injected anomalies are not captured by these statistics and the family fails.
Hyperparameters (feature set, lr, steps, L2) were chosen once by grid on the last 20% of train.in (file order), then trained on all of train.
```
```python
"""label-statlog: engineered anomaly statistics + balanced logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, full-batch, no RNG)
Features (on x = byte/255*8-4): mean, std, max|x-mean|, max|d1|, max|d2|,
best-split mean gap, best-split log variance ratio of x, best-split log
variance ratio of d2, kurtosis, var(d2)/var(x).
weights.bin: int32 magic 0x31525446, d, F; float32 mu[F], sd[F], w[F], b."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x31525446
EPS = 1e-6
LR, STEPS, L2 = 0.05, 4000, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    n, d = X.shape
    f = np.empty((n, 10), np.float64)
    mu = X.mean(1)
    sd = X.std(1)
    xc = X - mu[:, None]
    f[:, 0] = mu
    f[:, 1] = sd
    f[:, 2] = np.abs(xc).max(1)
    d1 = np.diff(X, 1)
    d2 = np.diff(X, 2)
    f[:, 3] = np.abs(d1).max(1)
    f[:, 4] = np.abs(d2).max(1)
    cs = np.cumsum(X, 1)
    cs2 = np.cumsum(X * X, 1)
    tot, tot2 = cs[:, -1], cs2[:, -1]
    idx = np.arange(4, 61)
    lm = cs[:, idx - 1] / idx
    rm = (tot[:, None] - cs[:, idx - 1]) / (d - idx)
    f[:, 5] = np.abs(rm - lm).max(1)
    lv = np.maximum(cs2[:, idx - 1] / idx - lm * lm, 0.0)
    rv = np.maximum((tot2[:, None] - cs2[:, idx - 1]) / (d - idx) - rm * rm, 0.0)
    f[:, 6] = np.abs(np.log(rv + EPS) - np.log(lv + EPS)).max(1)
    nd = d2.shape[1]
    cd = np.cumsum(d2 * d2, 1)
    j = np.arange(8, nd - 7)
    ld = cd[:, j - 1] / j
    rd = (cd[:, -1][:, None] - cd[:, j - 1]) / (nd - j)
    f[:, 7] = np.abs(np.log(rd + EPS) - np.log(ld + EPS)).max(1)
    f[:, 8] = (xc ** 4).mean(1) / (sd ** 4 + EPS)
    f[:, 9] = (d2.var(1) + EPS) / (sd ** 2 + EPS)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(X.astype(np.float64) / 255.0 * 8.0 - 4.0)
    mu, sd = F.mean(0), F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    n = len(y)
    cnt = np.bincount(y, minlength=2).astype(np.float64)
    cw = n / (2.0 * np.maximum(cnt, 1.0))
    w = np.zeros(Z.shape[1]); b = 0.0
    m = np.zeros_like(w); v = np.zeros_like(w); mb = vb = 0.0
    sw = cw[y]
    for t in range(1, STEPS + 1):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) * sw
        gw = Z.T @ g / n + L2 * w
        gb = g.sum() / n
        m = 0.9 * m + 0.1 * gw; v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, d, Z.shape[1])
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-statlog infer: ./infer weights.bin in.rec N
 * Recomputes the anomaly-statistic features in double, z-scores with the
 * stored mu/sd, scores with logistic w,b; output byte = score>0 ? 1 : 0.
 * weights.bin: int32 magic 0x31525446, d, F; float32 mu[F], sd[F], w[F], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EPS 1e-6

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
    if (nw < 12 || wb[0] != 0x46 || wb[1] != 0x54 || wb[2] != 0x52 || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d, F;
    memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4);
    if (d < 4 || F != 10 || nw != 12 + 4L * (3L * F + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *sd = mu + F, *w = sd + F;
    float bf; memcpy(&bf, w + F, 4); double b = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fx = malloc(sizeof(double) * F);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double X[256];
        for (int j = 0; j < d; j++) X[j] = xi[j] / 255.0 * 8.0 - 4.0;
        double m = 0, m2 = 0;
        for (int j = 0; j < d; j++) { m += X[j]; m2 += X[j] * X[j]; }
        m /= d; double var = m2 / d - m * m; if (var < 0) var = 0;
        double sdv = sqrt(var);
        double f2 = 0, f5 = 0, f6 = 0;
        for (int j = 0; j < d; j++) {
            double a = fabs(X[j] - m); if (a > f2) f2 = a;
        }
        double tot = m * d, tot2 = m2;
        for (int s = 4; s <= 60; s++) {
            double lm = tot * s / d / s; /* = mean of first s (uses running sums below) */
            /* recompute exactly with running sums for accuracy */
            double ls = 0, ls2 = 0;
            for (int j = 0; j < s; j++) { ls += X[j]; ls2 += X[j] * X[j]; }
            double rs = tot - ls, rs2 = tot2 - ls2;
            double lmv = ls / s, rmv = rs / (d - s);
            double gap = fabs(rmv - lmv); if (gap > f5) f5 = gap;
            double lv = ls2 / s - lmv * lmv; if (lv < 0) lv = 0;
            double rv = rs2 / (d - s) - rmv * rmv; if (rv < 0) rv = 0;
            double lr = fabs(log(rv + EPS) - log(lv + EPS)); if (lr > f6) f6 = lr;
        }
        (void)lm;
        double f3 = 0, f4 = 0, sd2sum = 0, sd2min = 1e300, f8 = 0, f9 = 0;
        double d2v[256]; int nd = d - 2;
        for (int j = 0; j + 1 < d; j++) {
            double dd = fabs(X[j + 1] - X[j]); if (dd > f3) f3 = dd;
        }
        for (int j = 0; j + 2 < d; j++) {
            double dd = X[j + 2] - 2 * X[j + 1] + X[j];
            d2v[j] = dd;
            double a = fabs(dd); if (a > f4) f4 = a;
            sd2sum += dd * dd;
        }
        double d2mean = 0;
        for (int j = 0; j < nd; j++) d2mean += d2v[j];
        d2mean /= nd;
        double d2var = sd2sum / nd - d2mean * d2mean; if (d2var < 0) d2var = 0;
        for (int s = 8; s <= nd - 8; s++) {
            double ls = 0, ls2 = 0;
            for (int j = 0; j < s; j++) { ls += d2v[j]; ls2 += d2v[j] * d2v[j]; }
            double rs = 0, rs2 = 0;
            for (int j = s; j < nd; j++) { rs += d2v[j]; rs2 += d2v[j] * d2v[j]; }
            double lm = ls / s, rm = rs / (nd - s);
            double lv = ls2 / s - lm * lm; if (lv < 0) lv = 0;
            double rv = rs2 / (nd - s) - rm * rm; if (rv < 0) rv = 0;
            double lr = fabs(log(rv + EPS) - log(lv + EPS)); if (lr > f7x) f7x = lr;
        }
        double f7 = f7x;
        for (int j = 0; j < d; j++) { double u = X[j] - m; f8 += u * u * u * u; }
        f8 = f8 / d / ((sdv * sdv * sdv * sdv) + EPS);
        f9 = (d2var + EPS) / (var + EPS);
        fx[0] = m; fx[1] = sdv; fx[2] = f2; fx[3] = f3; fx[4] = f4;
        fx[5] = f5; fx[6] = f6; fx[7] = f7; fx[8] = f8; fx[9] = f9;
        double s = b;
        for (int j = 0; j < F; j++) s += w[j] * ((fx[j] - mu[j]) / sd[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```