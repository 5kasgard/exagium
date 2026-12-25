```hypothesis
Family: label-anofeat — a hand-crafted statistical anomaly detector: seven per-window features
(max |z| vs global mean, max |residual| vs a 7-sample moving average, max first difference,
lag-1 autocorrelation, high-frequency energy ratio mean|d2|/mean|d1|, max prefix/suffix mean
split, residual std) fed to a full-batch logistic regression (Adam, zero init, no RNG).
Why: the injected anomalies (spike +-8sd, level shift +6sd, frequency change) are exactly what
these features respond to — spikes/shifts hit residual and split features, frequency change
drops lag-1 autocorrelation and raises the HF ratio — while normal noisy sinusoids are smooth,
so a single linear separator on these features should generalize better than a learned
256-entry-per-byte table that must discover smoothness from scratch. Cost: O(d) per item,
tiny weights, far cheaper than the table family. Failure mode: if dev accuracy is at or below
majority (~0.895) or below label-linear, the feature set is not separating the anomaly types
and the family should be dropped.
```

```python
"""label-anofeat: hand-crafted statistical features + logistic regression for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Features per 64-byte window (bytes mapped y = b*8/255 - 4):
 0 max |z| with global mean/sd           1 max |y - 7-sample moving average|
 2 max |first difference|                3 lag-1 Pearson autocorrelation
 4 mean|2nd diff| / (mean|1st diff|+eps) 5 max |prefix mean - suffix mean| over splits
 6 std of the moving-average residual
Weights file: int32 magic 0x534E4154, F, d; float32 gm, gs, fmu[F], fsd[F], W[F], b."""
import json, math, struct, sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

MAGIC = 0x534E4154
ITERS, LR, L2 = 2000, 0.05, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(y, gm, gs):
    """y: (n, d) float64 byte values; gm, gs: scalars."""
    n, d = y.shape
    z = np.abs((y - gm) / gs).max(axis=1)
    yp = np.pad(y, ((0, 0), (3, 3)), mode="edge")
    lm = sliding_window_view(yp, 7, axis=1).mean(axis=-1)
    resid = y - lm
    rmax = np.abs(resid).max(axis=1)
    rstd = resid.std(axis=1)
    d1 = np.diff(y, axis=1)
    dmax = np.abs(d1).max(axis=1)
    d2 = np.diff(y, 2, axis=1)
    hf = np.abs(d2).mean(axis=1) / (np.abs(d1).mean(axis=1) + 1e-6)
    yc = y - y.mean(axis=1, keepdims=True)
    den = (yc * yc).sum(axis=1) + 1e-12
    ac1 = (yc[:, :-1] * yc[:, 1:]).sum(axis=1) / den
    cs = np.cumsum(y, axis=1)
    tot = cs[:, -1:]
    i = np.arange(1, d)
    pm = cs[:, :-1] / i
    sm = (tot - cs[:, :-1]) / (d - i)
    shift = np.abs(pm - sm).max(axis=1)
    return np.stack([z, rmax, dmax, ac1, hf, shift, rstd], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    yv = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    Y = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    gm = Y.mean()
    gs = Y.std() or 1.0
    F = features(Y, gm, gs)
    fmu = F.mean(axis=0)
    fsd = F.std(axis=0)
    fsd = np.where(fsd < 1e-12, 1.0, fsd)
    Zf = (F - fmu) / fsd
    n = len(yv)
    w = np.zeros(F.shape[1])
    b = 0.0
    m = np.zeros_like(w); v = np.zeros_like(w); mb = 0.0; vb = 0.0
    for t in range(1, ITERS + 1):
        s = Zf @ w + b
        # numerically stable sigmoid + BCE gradient
        p = np.where(s >= 0, 1.0 / (1.0 + np.exp(-s)), np.exp(s) / (1.0 + np.exp(s)))
        g = (p - yv) / n
        gw = Zf.T @ g + L2 * w
        gb = g.sum()
        m = 0.9 * m + 0.1 * gw; v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, F.shape[1], d)
    out += struct.pack("<2f", gm, gs)
    out += fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x534E4154, F, d; float32 gm, gs, fmu[F], fsd[F], W[F], b.
 * Output record: one byte, 1 if logistic score > 0 else 0. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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
    if (nw < 12 || (nw & 3)) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F, d;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&d, wb + 8, 4);
    if (magic != 0x534E4154 || F < 1 || F > 64 || d < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    if (nw != 12L + 8L + 4L * (3 * (long)F + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *fl = (const float *)(wb + 12);
    double gm = fl[0], gs = fl[1] > 0 ? fl[1] : 1.0;
    const float *fmu = fl + 2, *fsd = fl + 2 + F, *W = fl + 2 + 2 * F;
    double bias; memcpy(&bias, fl + 2 + 3 * F, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char ob[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double *y = malloc(sizeof(double) * d);
        double sum = 0.0, sumsq = 0.0;
        for (int j = 0; j < d; j++) {
            y[j] = (double)xi[j] * (8.0 / 255.0) - 4.0;
            sum += y[j]; sumsq += y[j] * y[j];
        }
        double my = sum / d;
        double var = sumsq / d - my * my;
        double gsd = var > 0 ? sqrt(var) : 1.0;
        if (gsd < 1e-12) gsd = 1.0;
        /* f0: max |z| */
        double f0 = 0.0;
        for (int j = 0; j < d; j++) {
            double a = fabs((y[j] - gm) / gs);
            if (a > f0) f0 = a;
        }
        /* f1, f6: residual vs 7-sample moving average (edge-clipped window) */
        double f1 = 0.0, rsum = 0.0, rsq = 0.0;
        for (int j = 0; j < d; j++) {
            int lo = j >= 3 ? j - 3 : 0, hi = j + 3 <= d - 1 ? j + 3 : d - 1;
            double lm = 0.0;
            for (int t = lo; t <= hi; t++) lm += y[t];
            lm /= (double)(hi - lo + 1);
            double r = y[j] - lm;
            if (fabs(r) > f1) f1 = fabs(r);
            rsum += r; rsq += r * r;
        }
        double rm = rsum / d;
        double rvar = rsq / d - rm * rm;
        double f6v = rvar > 0 ? sqrt(rvar) : 0.0;
        /* f2: max |first diff|; f4: mean|d2| / mean|d1| */
        double f2 = 0.0, ad1 = 0.0, ad2 = 0.0;
        for (int j = 0; j + 1 < d; j++) {
            double dd = fabs(y[j + 1] - y[j]);
            if (dd > f2) f2 = dd;
            ad1 += dd;
        }
        ad1 /= (d - 1);
        for (int j = 0; j + 2 < d; j++)
            ad2 += fabs(y[j + 2] - 2.0 * y[j + 1] + y[j]);
        ad2 /= (d - 2);
        double f4 = ad2 / (ad1 + 1e-6);
        /* f3: lag-1 Pearson autocorrelation */
        double num = 0.0, den = 0.0;
        for (int j = 0; j < d; j++) {
            double c = y[j] - my;
            den += c * c;
            if (j + 1 < d) num += c * (y[j + 1] - my);
        }
        double f3 = num / (den + 1e-12);
        /* f5: max |prefix mean - suffix mean| over splits */
        double f5 = 0.0, csum = y[0];
        for (int s = 1; s < d; s++) {
            double pm = csum / s, sm = (sum - csum) / (d - s);
            double a = fabs(pm - sm);
            if (a > f5) f5 = a;
            csum += y[s];
        }
        double f[7] = {f0, f1, f2, f3, f4, f5, f6v};
        double score = bias;
        for (int j = 0; j < F && j < 7; j++) {
            double sd = fsd[j] > 0 ? fsd[j] : 1.0;
            score += (double)W[j] * ((f[j] - (double)fmu[j]) / sd);
        }
        ob[0] = score > 0.0 ? 1 : 0;
        put_rec(stdout, ob, 1);
        free(y);
    }
    return 0;
}
```