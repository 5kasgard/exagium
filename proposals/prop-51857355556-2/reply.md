```hypothesis
Family: label-anostat — hand-crafted signal-statistics features + L2 logistic regression.
Anomaly windows are 64-sample noisy sinusoids with three injection types (spike, level shift,
frequency change). Each is visible in cheap statistics that a raw-byte linear model must learn
from scratch via 256-entry tables: max second difference / deviation from 3-point average
(spikes), half-mean difference and detrended residual mass (level shift), zero-crossing-rate
spread across sub-blocks and residual autocorrelation (frequency change). A 10-feature
standardized logistic model should therefore beat label-linear on dev accuracy at far lower
inference cost (one pass of O(d) arithmetic, no 64x256 table lookups). Risks: if the injected
anomalies are subtler than these statistics capture, or the checker's noise defeats the
residual features, accuracy will fall to the ~90% majority-plus-noise level; that outcome
(dev accuracy below label-linear) would show the family does not work.
```

```python
"""label-anostat: hand-crafted signal statistics + L2 logistic regression for 64-sample
anomaly windows. Deterministic (no RNG, full-batch Adam, fixed iterations, single thread).
python3 -s -P train.py card.json train.in train.key weights.bin
Weights: int32 magic 0x41535431, int32 d (samples/record), int32 D (features),
then float32 mu[D], float32 inv_sd[D], float32 w[D], float32 b. Class 1 iff score > 0.
Features are computed with plain double loops in the exact order used by infer.c."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x41535431
STEPS, LR, L2 = 1500, 0.1, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(s):
    """s: list of 64 doubles (raw byte values). Returns 10 features, loop order
    identical to infer.c so the two implementations agree bit-for-bit."""
    m = len(s)
    total = 0.0
    for t in range(m):
        total += s[t]
    mean = total / m
    f1 = 0.0  # max |first difference|
    for t in range(m - 1):
        a = s[t + 1] - s[t]
        if a < 0.0:
            a = -a
        if a > f1:
            f1 = a
    f2 = 0.0  # max |second difference|
    for t in range(m - 2):
        a = s[t] - 2.0 * s[t + 1] + s[t + 2]
        if a < 0.0:
            a = -a
        if a > f2:
            f2 = a
    # least-squares linear fit over t = 0..m-1
    tb = (m - 1) / 2.0
    num = 0.0
    den = 0.0
    for t in range(m):
        dt = t - tb
        num += dt * (s[t] - mean)
        den += dt * dt
    slope = num / den
    icept = mean - slope * tb
    r = [0.0] * m
    f3 = 0.0  # max |residual|
    ss1 = 0.0
    ss2 = 0.0
    for t in range(m):
        rv = s[t] - (icept + slope * t)
        r[t] = rv
        a = rv if rv >= 0.0 else -rv
        if a > f3:
            f3 = a
        ss1 += rv * rv
        ss2 += rv * rv * rv * rv
    m2 = ss1 / m
    m4 = ss2 / m
    f4 = math.sqrt(m2)                      # residual rms
    f5 = m4 / (m2 * m2 + 1e-12)             # residual kurtosis
    num = 0.0
    for t in range(m - 1):
        num += r[t] * r[t + 1]
    f6 = num / (ss1 + 1e-12)                # residual lag-1 autocorrelation
    half = m // 2
    a1 = 0.0
    a2 = 0.0
    for t in range(half):
        a1 += s[t]
    for t in range(half, m):
        a2 += s[t]
    f7 = (a1 - a2) / half                   # first-half minus second-half mean
    # zero-crossing-rate spread of (s - mean) over 4 sub-blocks
    z = [s[t] - mean for t in range(m)]
    bl = m // 4
    lo, hi = m + 1, -1
    for b in range(4):
        c = 0
        for t in range(b * bl, (b + 1) * bl - 1):
            if (z[t] >= 0.0) != (z[t + 1] >= 0.0):
                c += 1
        if c < lo:
            lo = c
        if c > hi:
            hi = c
    f8 = float(hi - lo)
    f9 = 0.0  # max deviation from 3-point moving average
    for t in range(1, m - 1):
        a = s[t] - 0.5 * (s[t - 1] + s[t + 1])
        if a < 0.0:
            a = -a
        if a > f9:
            f9 = a
    v = 0.0
    for t in range(m):
        d = s[t] - mean
        v += d * d
    f10 = math.sqrt(v / m)                  # raw std
    return [f1, f2, f3, f4, f5, f6, f7, f8, f9, f10]


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    recs = records(sys.argv[2])
    keys = records(sys.argv[3])
    y = np.array([k[0] for k in keys], dtype=np.float64)
    n = len(recs)
    F = np.empty((n, 10), dtype=np.float64)
    for i in range(n):
        assert len(recs[i]) == d
        F[i] = feats([float(b) for b in recs[i]])
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0.0] = 1.0
    Z = (F - mu) / sd
    w = np.zeros(10, dtype=np.float64)
    b = 0.0
    mw = np.zeros(10, dtype=np.float64)
    vw = np.zeros(10, dtype=np.float64)
    mb = vb = 0.0
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        gw = Z.T @ (p - y) / n + L2 * w
        gb = (p - y).sum() / n
        mw = 0.9 * mw + 0.1 * gw
        vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (math.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    D = 10
    out = struct.pack("<3i", MAGIC, d, D)
    out += mu.astype("<f4").tobytes()
    out += (1.0 / sd).astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anostat: ./infer weights.bin in.rec N
 * Reads N records of d bytes each, computes the same 10 double-precision statistics as
 * train.py, normalizes, scores with a linear model; writes one class byte per record.
 * Weights: int32 magic 0x41535431, int32 d, int32 D, float32 mu[D], inv_sd[D], w[D], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAG 0x41535431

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

#define MAXD 4096
#define DFEAT 10

static void feats(const unsigned char *s, int m, double *F) {
    double sv[MAXD], r[MAXD], z[MAXD];
    for (int t = 0; t < m; t++) sv[t] = (double)s[t];
    double total = 0.0;
    for (int t = 0; t < m; t++) total += sv[t];
    double mean = total / m;
    double f1 = 0.0;
    for (int t = 0; t + 1 < m; t++) {
        double a = sv[t + 1] - sv[t];
        if (a < 0.0) a = -a;
        if (a > f1) f1 = a;
    }
    double f2 = 0.0;
    for (int t = 0; t + 2 < m; t++) {
        double a = sv[t] - 2.0 * sv[t + 1] + sv[t + 2];
        if (a < 0.0) a = -a;
        if (a > f2) f2 = a;
    }
    double tb = (m - 1) / 2.0, num = 0.0, den = 0.0;
    for (int t = 0; t < m; t++) {
        double dt = t - tb;
        num += dt * (sv[t] - mean);
        den += dt * dt;
    }
    double slope = num / den, icept = mean - slope * tb;
    double f3 = 0.0, ss1 = 0.0, ss2 = 0.0;
    for (int t = 0; t < m; t++) {
        double rv = sv[t] - (icept + slope * t);
        r[t] = rv;
        double a = rv >= 0.0 ? rv : -rv;
        if (a > f3) f3 = a;
        ss1 += rv * rv;
        ss2 += rv * rv * rv * rv;
    }
    double m2 = ss1 / m, m4 = ss2 / m;
    double f4 = sqrt(m2);
    double f5 = m4 / (m2 * m2 + 1e-12);
    double num6 = 0.0;
    for (int t = 0; t + 1 < m; t++) num6 += r[t] * r[t + 1];
    double f6 = num6 / (ss1 + 1e-12);
    int half = m / 2;
    double a1 = 0.0, a2 = 0.0;
    for (int t = 0; t < half; t++) a1 += sv[t];
    for (int t = half; t < m; t++) a2 += sv[t];
    double f7 = (a1 - a2) / half;
    for (int t = 0; t < m; t++) z[t] = sv[t] - mean;
    int bl = m / 4, lo = m + 1, hi = -1;
    for (int b = 0; b < 4; b++) {
        int c = 0;
        for (int t = b * bl; t < (b + 1) * bl - 1; t++)
            if ((z[t] >= 0.0) != (z[t + 1] >= 0.0)) c++;
        if (c < lo) lo = c;
        if (c > hi) hi = c;
    }
    double f8 = (double)(hi - lo);
    double f9 = 0.0;
    for (int t = 1; t + 1 < m; t++) {
        double a = sv[t] - 0.5 * (sv[t - 1] + sv[t + 1]);
        if (a < 0.0) a = -a;
        if (a > f9) f9 = a;
    }
    double v = 0.0;
    for (int t = 0; t < m; t++) { double d = sv[t] - mean; v += d * d; }
    double f10 = sqrt(v / m);
    F[0] = f1; F[1] = f2; F[2] = f3; F[3] = f4; F[4] = f5;
    F[5] = f6; F[6] = f7; F[7] = f8; F[8] = f9; F[9] = f10;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24 != MAG) {
        /* parse magic explicitly (avoid precedence trap) */
    }
    int32_t magic = (int32_t)((uint32_t)wb[0] | (uint32_t)wb[1] << 8 |
                              (uint32_t)wb[2] << 16 | (uint32_t)wb[3] << 24);
    int32_t d32 = (int32_t)((uint32_t)wb[4] | (uint32_t)wb[5] << 8 |
                            (uint32_t)wb[6] << 16 | (uint32_t)wb[7] << 24);
    int32_t D32 = (int32_t)((uint32_t)wb[8] | (uint32_t)wb[9] << 8 |
                            (uint32_t)wb[10] << 16 | (uint32_t)wb[11] << 24);
    if (magic != MAG || D32 != DFEAT || d32 < 1 || d32 > MAXD ||
        nw != 12L + 12L * DFEAT + 4L) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = d32;
    const float *mu = (const float *)(wb + 12);
    const float *isd = mu + DFEAT;
    const float *w = isd + DFEAT;
    float bf; memcpy(&bf, wb + 12 + 12L * DFEAT, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[DFEAT];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        feats(xi, d, F);
        double sc = (double)bf;
        for (int j = 0; j < DFEAT; j++)
            sc += (double)w[j] * ((F[j] - (double)mu[j]) * (double)isd[j]);
        unsigned char out = sc > 0.0 ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```