```hypothesis
Family: label-resid — a feature-space linear anomaly scorer. Instead of learning from raw bytes, train.py
extracts 7 hand-crafted, scale-free statistics per 64-sample window (linear-detrend residuals: max|z|, mean|z|,
kurtosis, lag-1 autocorr, tail fraction; half-window mean shift; half-window slope difference), then fits a
deterministic full-batch logistic model. The three injected anomaly types (spike, level shift, frequency change)
map directly onto max|z|/kurtosis, half-mean shift, and slope-difference, so a linear model on these features
should separate the 10% positives far better than a linear model on z-scored bytes (label-linear), which must
discover temporal structure from scratch. All feature computation is reimplemented identically in C (double),
so infer is ~300 flops/item — far cheaper per item than any table lookup family. The decision offset is tuned
only on the card's last-20% tuning split, then the model is refit on all of train. Failure mode: if the noisy
sinusoid baselines make these statistics non-discriminative (accuracy no better than label-linear on dev), or
if float drift between numpy and C flips argmax near the boundary, the family does not help.
```

```python
"""label-resid: hand-crafted residual-statistic features + logistic model for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single process)
Features (all computed from bytes b -> x = b*8/255 - 4, linear detrend r = x - line):
  f1 max|r|/sd(r), f2 mean|r|/sd(r), f3 |mean(x2)-mean(x1)|/sd(x), f4 mean(r^4)/sd(r)^4,
  f5 lag-1 autocorr of r, f6 fraction(|r|>3), f7 |slope(second half)-slope(first half)|/sd(r).
Weights: int32 magic 0x53455246, int32 d, int32 F; float64 mu[F], sd[F], w[F+1] (last = bias, incl. tuned offset)."""
import json
import os
import struct
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np

MAGIC = 0x53455246
ITERS, LR, L2 = 4000, 0.5, 1e-4


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    x = X * (8.0 / 255.0) - 4.0
    tt = np.arange(d, dtype=np.float64)
    mt = tt.mean()
    stt = ((tt - mt) ** 2).mean()
    mx = x.mean(axis=1)
    slope = (x * (tt - mt)).mean(axis=1) / stt
    r = x - (mx + slope * (tt - mt))[None, :]
    sig = r.std(axis=1) + 1e-12
    sdx = x.std(axis=1) + 1e-12
    d1 = d // 2
    m1 = x[:, :d1].mean(axis=1)
    m2 = x[:, d1:].mean(axis=1)
    t1, t2 = tt[:d1], tt[d1:]
    s1 = ((x[:, :d1] - m1[:, None]) * (t1 - t1.mean())).mean(axis=1) / ((t1 - t1.mean()) ** 2).mean()
    s2 = ((x[:, d1:] - m2[:, None]) * (t2 - t2.mean())).mean(axis=1) / ((t2 - t2.mean()) ** 2).mean()
    F = np.stack([
        np.abs(r).max(axis=1) / sig,
        np.abs(r).mean(axis=1) / sig,
        np.abs(m2 - m1) / sdx,
        (r ** 4).mean(axis=1) / sig ** 4,
        (r[:, 1:] * r[:, :-1]).mean(axis=1) / sig ** 2,
        (np.abs(r) > 3.0).mean(axis=1),
        np.abs(s2 - s1) / sig,
    ], axis=1)
    return F


def fit(Z, y, cw):
    n, k = Z.shape
    w = np.zeros(k, dtype=np.float64)
    sw = np.where(y == 1, cw, 1.0)
    l2 = np.full(k, L2)
    l2[-1] = 0.0  # no penalty on bias
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w)))
        g = (Z * ((p - y) * sw)[:, None]).sum(axis=0) / sw.sum() + l2 * w
        w -= LR * g
    return w


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    ntr = n - n // 5  # tuning split = last 20% in file order

    Ftr, Ftu = feats(X[:ntr]), feats(X[ntr:])
    mu, sd = Ftr.mean(axis=0), Ftr.std(axis=0)
    sd[sd == 0.0] = 1.0
    Str = np.concatenate([(Ftr - mu) / sd, np.ones((ntr, 1))], axis=1)
    Stu = np.concatenate([(Ftu - mu) / sd, np.ones((n - ntr, 1))], axis=1)

    npos = int((y[:ntr] == 1).sum())
    cw = float((ntr - npos) / npos) if npos else 1.0
    w0 = fit(Str, y[:ntr], cw)

    # tune decision offset on the tuning split only
    z = Stu @ w0
    grid = np.linspace(-1.5, 1.5, 61)
    accs = [float(((z + delta > 0).astype(np.int64) == y[ntr:]).mean()) for delta in grid]
    delta = float(grid[int(np.argmax(accs))])

    # refit on all of train with the tuned offset folded into the bias
    Fall = feats(X)
    mu, sd = Fall.mean(axis=0), Fall.std(axis=0)
    sd[sd == 0.0] = 1.0
    Sall = np.concatenate([(Fall - mu) / sd, np.ones((n, 1))], axis=1)
    w = fit(Sall, y, cw)
    w[-1] += delta

    out = struct.pack("<2i", MAGIC, d) + struct.pack("<i", w.shape[0] - 1)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes() + w.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N
 * Recomputes the 7 residual-statistic features per record (identical formulas to train.py, in double),
 * applies the stored standardized linear model, and emits one byte: 1 if z > 0 else 0.
 * Weights: int32 magic 0x53455246, int32 d, int32 F; float64 mu[F], sd[F], w[F+1]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x53455246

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t mg, d, F;
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&mg, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4);
    if (mg != MAGIC || d < 8 || F < 1 || F > 1024 ||
        nw != 12 + 8L * (3L * F + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 12);
    const double *sd = mu + F;
    const double *w = sd + F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    double *f = malloc(sizeof(double) * (size_t)F);
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double tsum = 0.0, xsum = 0.0;
        for (int j = 0; j < d; j++) { tsum += j; xsum += xi[j] * (8.0 / 255.0) - 4.0; }
        double mt = tsum / d, mx = xsum / d;
        double stt = 0.0, stx = 0.0;
        for (int j = 0; j < d; j++) {
            double v = xi[j] * (8.0 / 255.0) - 4.0;
            stt += (j - mt) * (j - mt); stx += (j - mt) * (v - mx);
        }
        double slope = stx / stt;
        double sr = 0.0, sar = 0.0, smax = 0.0, s4 = 0.0, ac = 0.0, tail = 0.0, rprev = 0.0;
        for (int j = 0; j < d; j++) {
            double v = xi[j] * (8.0 / 255.0) - 4.0;
            double r = v - (mx + slope * (j - mt));
            sr += r * r; sar += fabs(r); s4 += r * r * r * r;
            if (fabs(r) > smax) smax = fabs(r);
            if (fabs(r) > 3.0) tail += 1.0;
            if (j > 0) ac += r * rprev;
            rprev = r;
        }
        double sig = 0.0;
        { double v = sr / d; /* sqrt */ double g = v > 0 ? v : 1e-24, gg = g;
          for (int it = 0; it < 60; it++) { gg = 0.5 * (gg + g / gg); } sig = gg; }
        if (sig < 1e-12) sig = 1e-12;
        double sdx = 0.0;
        { double v = 0.0; for (int j = 0; j < d; j++) {
              double u = xi[j] * (8.0 / 255.0) - 4.0; v += (u - mx) * (u - mx); }
          double g = v / d > 0 ? v / d : 1e-24, gg = g;
          for (int it = 0; it < 60; it++) { gg = 0.5 * (gg + g / gg); } sdx = gg; }
        if (sdx < 1e-12) sdx = 1e-12;
        int d1 = d / 2;
        double m1 = 0.0, m2 = 0.0;
        for (int j = 0; j < d1; j++) m1 += xi[j] * (8.0 / 255.0) - 4.0;
        for (int j = d1; j < d; j++) m2 += xi[j] * (8.0 / 255.0) - 4.0;
        m1 /= d1; m2 /= (double)(d - d1);
        double t1m = 0.0, t2m = 0.0;
        for (int j = 0; j < d1; j++) t1m += j; t1m /= d1;
        for (int j = d1; j < d; j++) t2m += j; t2m /= (double)(d - d1);
        double s1n = 0.0, s1d = 0.0, s2n = 0.0, s2d = 0.0;
        for (int j = 0; j < d1; j++) {
            double v = xi[j] * (8.0 / 255.0) - 4.0;
            s1n += (j - t1m) * (v - m1); s1d += (j - t1m) * (j - t1m);
        }
        for (int j = d1; j < d; j++) {
            double v = xi[j] * (8.0 / 255.0) - 4.0;
            s2n += (j - t2m) * (v - m2); s2d += (j - t2m) * (j - t2m);
        }
        f[0] = smax / sig;
        f[1] = (sar / d) / sig;
        f[2] = fabs(m2 - m1) / sdx;
        f[3] = (s4 / d) / (sig * sig * sig * sig);
        f[4] = (ac / (d - 1)) / (sig * sig);
        f[5] = tail / d;
        f[6] = fabs(s2n / s2d - s1n / s1d) / sig;
        double z = w[F];
        for (int j = 0; j < F; j++) z += w[j] * ((f[j] - mu[j]) / sd[j]);
        unsigned char out = z > 0.0 ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```