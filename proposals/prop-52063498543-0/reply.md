```hypothesis
Family: resid-logist — hand-crafted anomaly-detection features plus a deterministic logistic head, exported as a flat weight file and computed entirely inside infer.c.
Rationale: injected anomalies are large, structured events (±8 sd spikes, +6 sd level shifts, frequency changes), so a handful of physically motivated statistics — half-window mean shift, linear-fit residuals, first/second-difference magnitudes, neighbor-smoothed deviations, and exceedance counts — should separate the classes far better than a generic linear table over raw bytes, at similar per-item cost (one pass over 64 bytes, ~2-3k instructions).
Failure mode: if dev accuracy of resid-logist is <= label-linear (0.9595) or within its cost band without an accuracy gain, the hypothesis is refuted.
All arithmetic is done in the same order in train.py and infer.c (double precision, sequential sums) so training and inference agree; no RNG, so double training is byte-identical.
```

```python
"""resid-logist: anomaly-detection residual features + logistic head for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features (computed identically in infer.c, sequential double sums):
  0 half-mean shift (last 32 - first 32)      1 range (max-min)
  2 max |first diff|  3 mean |first diff|  4 std of first diff
  5 max |second diff|
  6 max |resid from linear fit|  7 mean |resid|  8 std of resid
  9 count |first diff|>25  10 count |first diff|>50  11 count |resid|>40
 12 mean |x - 9-wide centered smooth|  13 max of same  14 mean(last8)-mean(first8)
Weights: int32 magic 0x52474C31, int32 D=15, float32 mu[D], sd[D], w[D], bias."""
import json, math, struct, sys

import numpy as np

D = 15
MAGIC = 0x52474C31
LR, ITERS, L2 = 0.5, 4000, 1e-3


def features(b):
    n = 64
    Sy = 0.0
    SySq = 0.0
    for t in range(n):
        v = float(b[t])
        Sy += v
        SySq += v * v
    mean = Sy / n
    var = SySq / n - mean * mean
    if var < 0.0:
        var = 0.0
    f = [0.0] * D
    # 1 range
    mn = float(b[0]); mx = float(b[0])
    for t in range(1, n):
        v = float(b[t])
        if v < mn: mn = v
        if v > mx: mx = v
    f[1] = mx - mn
    # first diffs
    maxd = 0.0; sumad = 0.0; sumdsq = 0.0; c25 = 0; c50 = 0
    for t in range(n - 1):
        d = float(b[t + 1] - b[t])
        ad = d if d >= 0.0 else -d
        if ad > maxd: maxd = ad
        sumad += ad
        sumdsq += d * d
        if ad > 25.0: c25 += 1
        if ad > 50.0: c50 += 1
    f[2] = maxd
    f[3] = sumad / (n - 1)
    vd = sumdsq / (n - 1) - f[3] * f[3]
    if vd < 0.0: vd = 0.0
    f[4] = math.sqrt(vd)
    # second diffs
    maxd2 = 0.0
    for t in range(n - 2):
        d2 = float(b[t + 2] - 2 * b[t + 1] + b[t])
        a = d2 if d2 >= 0.0 else -d2
        if a > maxd2: maxd2 = a
    f[5] = maxd2
    # linear fit residuals
    St = 0.0; Stt = 0.0; Sty = 0.0
    for t in range(n):
        v = float(b[t])
        St += t
        Stt += t * t
        Sty += t * v
    den = n * Stt - St * St
    slope = (n * Sty - St * Sy) / den
    intercept = (Sy - slope * St) / n
    maxr = 0.0; sumar = 0.0; sumrsq = 0.0; c40 = 0
    for t in range(n):
        r = float(b[t]) - (intercept + slope * t)
        ar = r if r >= 0.0 else -r
        if ar > maxr: maxr = ar
        sumar += ar
        sumrsq += r * r
        if ar > 40.0: c40 += 1
    f[6] = maxr
    f[7] = sumar / n
    vr = sumrsq / n - f[7] * f[7]
    if vr < 0.0: vr = 0.0
    f[8] = math.sqrt(vr)
    f[9] = float(c25)
    f[10] = float(c50)
    f[11] = float(c40)
    # centered 9-wide smooth deviation
    sumsad = 0.0; maxsad = 0.0
    for t in range(n):
        lo = t - 4
        if lo < 0: lo = 0
        hi = t + 5
        if hi > n: hi = n
        s = 0.0
        for u in range(lo, hi):
            s += float(b[u])
        sm = s / (hi - lo)
        a = float(b[t]) - sm
        if a < 0.0: a = -a
        sumsad += a
        if a > maxsad: maxsad = a
    f[12] = sumsad / n
    f[13] = maxsad
    # end means
    s1 = 0.0; s2 = 0.0
    for t in range(32):
        s1 += float(b[t])
        s2 += float(b[t + 32])
    f[0] = s2 / 32.0 - s1 / 32.0
    s1 = 0.0; s2 = 0.0
    for t in range(8):
        s1 += float(b[t])
        s2 += float(b[n - 8 + t])
    f[14] = s2 / 8.0 - s1 / 8.0
    return f


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    json.load(open(sys.argv[1]))
    Xr = records(sys.argv[2])
    yr = records(sys.argv[3])
    n = len(Xr)
    X = np.zeros((n, D), dtype=np.float64)
    for i in range(n):
        row = features(Xr[i])
        for j in range(D):
            X[i, j] = row[j]
    y = np.array([r[0] for r in yr], dtype=np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = (X - mu) / sd
    pos = y.sum()
    wpos = (n - pos) / max(pos, 1.0)
    sw = np.where(y > 0.5, wpos, 1.0) / n
    w = np.zeros(D)
    b0 = 0.0
    for _ in range(ITERS):
        s = Z @ w + b0
        # sigmoid
        p = np.empty_like(s)
        for i in range(len(s)):
            if s[i] >= 0.0:
                e = math.exp(-s[i]) if s[i] < 35.0 else 0.0
                p[i] = 1.0 / (1.0 + e)
            else:
                e = math.exp(s[i]) if s[i] > -35.0 else 0.0
                p[i] = e / (1.0 + e)
        g = sw * (p - y)
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        w -= LR * gw
        b0 -= LR * gb
    out = struct.pack("<ii", MAGIC, D)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b0)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* resid-logist: ./infer weights.bin in.rec N
 * Reads 64-byte records, computes the same 15 anomaly features as train.py
 * (identical operation order, double precision), z-scores with stored stats,
 * and emits one byte: 1 if score > 0 else 0.
 * Weights: int32 magic 0x52474C31, int32 D, float32 mu[D], sd[D], w[D], bias. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 15
#define MAGIC 0x52474C31

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void features(const unsigned char *b, double f[D]) {
    int n = 64, t, u;
    double Sy = 0.0, SySq = 0.0;
    for (t = 0; t < n; t++) { double v = (double)b[t]; Sy += v; SySq += v * v; }
    double mean = Sy / n, var = SySq / n - mean * mean;
    if (var < 0.0) var = 0.0;
    (void)var;
    double mn = (double)b[0], mx = (double)b[0];
    for (t = 1; t < n; t++) {
        double v = (double)b[t];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    f[1] = mx - mn;
    double maxd = 0.0, sumad = 0.0, sumdsq = 0.0;
    int c25 = 0, c50 = 0;
    for (t = 0; t < n - 1; t++) {
        double d = (double)b[t + 1] - (double)b[t];
        double ad = d >= 0.0 ? d : -d;
        if (ad > maxd) maxd = ad;
        sumad += ad;
        sumdsq += d * d;
        if (ad > 25.0) c25++;
        if (ad > 50.0) c50++;
    }
    f[2] = maxd;
    f[3] = sumad / (n - 1);
    double vd = sumdsq / (n - 1) - f[3] * f[3];
    if (vd < 0.0) vd = 0.0;
    f[4] = sqrt(vd);
    double maxd2 = 0.0;
    for (t = 0; t < n - 2; t++) {
        double d2 = (double)b[t + 2] - 2.0 * (double)b[t + 1] + (double)b[t];
        double a = d2 >= 0.0 ? d2 : -d2;
        if (a > maxd2) maxd2 = a;
    }
    f[5] = maxd2;
    double St = 0.0, Stt = 0.0, Sty = 0.0;
    for (t = 0; t < n; t++) {
        double v = (double)b[t];
        St += t;
        Stt += (double)t * (double)t;
        Sty += (double)t * v;
    }
    double den = (double)n * Stt - St * St;
    double slope = ((double)n * Sty - St * Sy) / den;
    double intercept = (Sy - slope * St) / (double)n;
    double maxr = 0.0, sumar = 0.0, sumrsq = 0.0;
    int c40 = 0;
    for (t = 0; t < n; t++) {
        double r = (double)b[t] - (intercept + slope * (double)t);
        double ar = r >= 0.0 ? r : -r;
        if (ar > maxr) maxr = ar;
        sumar += ar;
        sumrsq += r * r;
        if (ar > 40.0) c40++;
    }
    f[6] = maxr;
    f[7] = sumar / n;
    double vr = sumrsq / n - f[7] * f[7];
    if (vr < 0.0) vr = 0.0;
    f[8] = sqrt(vr);
    f[9] = (double)c25;
    f[10] = (double)c50;
    f[11] = (double)c40;
    double sumsad = 0.0, maxsad = 0.0;
    for (t = 0; t < n; t++) {
        int lo = t - 4; if (lo < 0) lo = 0;
        int hi = t + 5; if (hi > n) hi = n;
        double s = 0.0;
        for (u = lo; u < hi; u++) s += (double)b[u];
        double sm = s / (double)(hi - lo);
        double a = (double)b[t] - sm;
        if (a < 0.0) a = -a;
        sumsad += a;
        if (a > maxsad) maxsad = a;
    }
    f[12] = sumsad / n;
    f[13] = maxsad;
    double s1 = 0.0, s2 = 0.0;
    for (t = 0; t < 32; t++) { s1 += (double)b[t]; s2 += (double)b[t + 32]; }
    f[0] = s2 / 32.0 - s1 / 32.0;
    s1 = 0.0; s2 = 0.0;
    for (t = 0; t < 8; t++) { s1 += (double)b[t]; s2 += (double)b[n - 8 + t]; }
    f[14] = s2 / 8.0 - s1 / 8.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d;
    memcpy(&magic, wb, 4);
    memcpy(&d, wb + 4, 4);
    if (magic != MAGIC || d != D) { fprintf(stderr, "bad weights\n"); return 3; }
    if (nw != 8 + 4L * (3 * D + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8);
    const float *sd = mu + D;
    const float *w = sd + D;
    float biasf;
    memcpy(&biasf, wb + 8 + 4L * 3 * D, 4);
    for (int j = 0; j < D; j++)
        if (!(sd[j] > 0.0f)) { fprintf(stderr, "bad weights\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[D];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = (uint32_t)x[pos] | (uint32_t)x[pos + 1] << 8 |
                     (uint32_t)x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        const unsigned char *r = x + pos + 4;
        pos += 4 + k;
        features(r, f);
        double s = (double)biasf;
        for (int j = 0; j < D; j++)
            s += ((f[j] - (double)mu[j]) / (double)sd[j]) * (double)w[j];
        unsigned char out = s > 0.0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```