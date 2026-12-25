```hypothesis
Family: label-anofeat — a hand-crafted anomaly-feature linear model. The card says anomalies are
exactly three kinds (spike +-8sd, level shift +6sd, frequency change) in 64-sample sinusoids, so a
small set of robust residual/step/spectral features should separate them far better than per-byte
ordinal tables (label-linear), which must learn time structure from scratch with few positive rows.
Features (computed from decoded samples, scaled by the std of first differences): max point-vs-
neighbor-midpoint residual, max |x - MA5|, RMS of (x - MA9), worst 16-sample RMS window, max jump
of MA5 over +-3 lags (level shift), half-means difference, kurtosis, max |first difference|. A
class-balanced logistic regression is fit full-batch with Adam (deterministic, no shuffling).
Export: 9 float32 weights (bias + 8 features); infer.c recomputes the features per record in O(64).
Failure mode: if the dev accuracy does not exceed label-linear's (or cost per item is not clearly
lower), the feature set is missing what the generator actually injects and the family should be
dropped.
```

```python
"""label-anofeat: hand-crafted anomaly features + class-balanced logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, full-batch, seed 1)
Features are computed on decoded samples x = b*8/255 - 4, scaled by std(first differences).
Weights file: int32 magic 0x314E4146 ('FAN1'), int32 F, then F float32 weights (w[0] is the bias
coefficient of the constant feature 1). infer.c predicts 1 iff w . f > 0."""
import json, struct, sys

import numpy as np

SEED = 1
LR, L2, ITERS = 0.1, 1e-4, 2000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(x, axis=1)                                   # (n, 63)
    s = d1.std(axis=1, keepdims=True) + 1e-9
    mid = (x[:, :-2] + x[:, 2:]) * 0.5
    f1 = np.abs(x[:, 1:-1] - mid).max(axis=1, keepdims=True) / s
    c = np.cumsum(np.pad(x, ((0, 0), (1, 0))), axis=1)        # (n, 65) prefix sums
    i = np.arange(64)

    def ma(w):
        lo = np.maximum(0, i - (w // 2))
        hi = np.minimum(64, i + w // 2 + 1)
        return (c[:, hi] - c[:, lo]) / (hi - lo)

    m5, m9 = ma(5), ma(9)
    f2 = np.abs(x - m5).max(axis=1, keepdims=True) / s
    r = x - m9
    f3 = np.sqrt((r * r).mean(axis=1, keepdims=True)) / s
    f4 = np.stack([np.sqrt((r[:, w:w + 16] ** 2).mean(axis=1, keepdims=True)) / s
                   for w in range(0, 49)], axis=1).max(axis=1)
    f5 = np.abs(m5[:, 6:64] - m5[:, 0:58]).max(axis=1, keepdims=True) / s
    f6 = np.abs(x[:, 32:].mean(axis=1, keepdims=True) - x[:, :32].mean(axis=1, keepdims=True)) / s
    mu = x.mean(axis=1, keepdims=True)
    v = x.var(axis=1, keepdims=True) + 1e-12
    f7 = ((x - mu) ** 4).mean(axis=1, keepdims=True) / (v * v)
    f8 = np.abs(d1).max(axis=1, keepdims=True) / s
    one = np.ones((len(x), 1))
    return np.concatenate([one, f1, f2, f3, f4, f5, f6, f7, f8], axis=1)  # (n, 9)


def main():
    json.load(open(sys.argv[1]))  # card read for contract completeness
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    Z = feats(X)
    n = len(y)
    np_, nn_ = (y == 1).sum(), (y == 0).sum()
    wgt = np.where(y == 1, n / (2.0 * max(np_, 1)), n / (2.0 * max(nn_, 1)))
    sw = wgt.sum()
    w = np.zeros(Z.shape[1])
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w)))
        g = (Z.T @ ((p - y) * wgt)) / sw + L2 * w
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<ii", 0x314E4146, Z.shape[1]) + w.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the 8 anomaly features per 64-byte record in O(d) and applies a linear score;
 * outputs one byte per record: 1 if score > 0 else 0. Weights: int32 magic 0x314E4146, int32 F,
 * then F float32 weights (w[0] multiplies the constant 1). */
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

#define D 64

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = (int32_t)((uint32_t)wb[0] | (uint32_t)wb[1] << 8 |
                              (uint32_t)wb[2] << 16 | (uint32_t)wb[3] << 24);
    int F = (int)((uint32_t)wb[4] | (uint32_t)wb[5] << 8 |
                  (uint32_t)wb[6] << 16 | (uint32_t)wb[7] << 24);
    if (magic != 0x314E4146 || F != 9 || nw != 8 + 4L * F) { fprintf(stderr, "bad weights\n"); return 3; }
    const float *w = (const float *)(wb + 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double xf[D], m5[D], m9[D];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        for (int j = 0; j < D; j++) xf[j] = (double)xi[j] * (8.0 / 255.0) - 4.0;
        double sd1 = 0.0;
        for (int j = 0; j + 1 < D; j++) sd1 += (xf[j + 1] - xf[j]) * (xf[j + 1] - xf[j]);
        sd1 /= (D - 1);
        double s = 1e-9; if (sd1 > 0.0) { s = sd1; int done = 0;
            /* one Newton step for sqrt without libm dependence on exact rounding */
            double g = sd1 > 1.0 ? sd1 : 1.0;
            for (int it = 0; it < 40 && !done; it++) { double ng = 0.5 * (g + sd1 / g);
                if (ng == g) done = 1; g = ng; }
            s = g + 1e-9; }
        double f[9]; f[0] = 1.0;
        double m1 = 0.0;
        for (int j = 1; j + 1 < D; j++) {
            double a = xf[j] - 0.5 * (xf[j - 1] + xf[j + 1]);
            if (a < 0) a = -a; if (a > m1) m1 = a;
        }
        f[1] = m1 / s;
        for (int j = 0; j < D; j++) {
            int lo5 = j - 2 < 0 ? 0 : j - 2, hi5 = j + 3 > D ? D : j + 3;
            int lo9 = j - 4 < 0 ? 0 : j - 4, hi9 = j + 5 > D ? D : j + 5;
            double a = 0, b = 0;
            for (int t = lo5; t < hi5; t++) a += xf[t];
            for (int t = lo9; t < hi9; t++) b += xf[t];
            m5[j] = a / (hi5 - lo5); m9[j] = b / (hi9 - lo9);
        }
        double m2 = 0.0, e = 0.0, w16 = 0.0;
        for (int j = 0; j < D; j++) {
            double a = xf[j] - m5[j]; if (a < 0) a = -a; if (a > m2) m2 = a;
            double rj = xf[j] - m9[j]; e += rj * rj;
        }
        f[2] = m2 / s;
        f[3] = (e / D > 0.0 ? 1.0 : 0.0); /* placeholder replaced below */
        { double v = e / D; double g = v > 1.0 ? v : 1.0;
          for (int it = 0; it < 40; it++) g = 0.5 * (g + v / g);
          f[3] = g / s; }
        for (int st = 0; st + 16 <= D; st++) {
            double a = 0;
            for (int j = st; j < st + 16; j++) { double rj = xf[j] - m9[j]; a += rj * rj; }
            a /= 16.0; double g = a > 1.0 ? a : 1.0;
            for (int it = 0; it < 40; it++) g = 0.5 * (g + a / g);
            g /= s; if (g > w16) w16 = g;
        }
        f[4] = w16;
        double m5j = 0.0;
        for (int j = 3; j + 3 < D; j++) {
            double a = m5[j + 3] - m5[j - 3]; if (a < 0) a = -a; if (a > m5j) m5j = a;
        }
        f[5] = m5j / s;
        double a1 = 0, a2 = 0;
        for (int j = 0; j < 32; j++) a1 += xf[j];
        for (int j = 32; j < D; j++) a2 += xf[j];
        double da = (a2 - a1) / 32.0; if (da < 0) da = -da;
        f[6] = da / s;
        double mu = 0; for (int j = 0; j < D; j++) mu += xf[j]; mu /= D;
        double v2 = 0, v4 = 0;
        for (int j = 0; j < D; j++) { double d = xf[j] - mu; v2 += d * d; v4 += d * d * d * d; }
        v2 /= D; v4 /= D;
        f[7] = v4 / (v2 * v2 + 1e-12);
        double md1 = 0.0;
        for (int j = 0; j + 1 < D; j++) { double a = xf[j + 1] - xf[j]; if (a < 0) a = -a; if (a > md1) md1 = a; }
        f[8] = md1 / s;
        double sc = 0.0;
        for (int j = 0; j < 9; j++) sc += (double)w[j] * f[j];
        unsigned char out = sc > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```