```hypothesis
Family: label-structresid — a "structured residual detector". Instead of learning on raw bytes, it decodes
each window back to sample values and computes 7 hand-built physical features that directly match the three
injection types: (1) max |second difference| for spikes, (2) half-mean difference and per-half slope difference
for level shifts, (3) per-half zero-crossing count difference of the detrended signal for frequency changes,
plus detrended-residual max/std and max |first difference| as generic outlier energy. A weighted logistic
regression (positives up-weighted ~3x to fix the 10% class imbalance) is trained in Python on these features.
This should beat label-linear, which must learn the decoding/derivative structure from byte lookup tables with
only 4000 examples; the features make the three anomaly mechanisms almost linearly separable. Failure mode:
if the checker shows accuracy <= label-linear, the feature set is missing the generator's structure (e.g.
noise level or freq-change geometry differs from assumption) and the family should be dropped.
```

```python
"""Structured residual detector for the anomaly task (label-structresid).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per 64-sample window (decoded to values v = x*8/255 - 4):
  f1 max |v[t]-2v[t-1]+v[t-2]|        (spike)
  f2 mean(v[32:])-mean(v[:32])        (level shift)
  f3 max |linear-fit residual|        (spike/shift)
  f4 |zero-crossings(detrended, 2nd half) - (1st half)|   (frequency change)
  f5 std of linear-fit residual       (generic energy)
  f6 max |v[t]-v[t-1]|                (first-difference energy)
  f7 |slope(2nd half) - slope(1st half)| of linear fits   (freq change / shift)
Standardized, clipped to +/-6; weighted logistic regression (positive weight 3.0),
full-batch Adam, 3000 steps, lr 0.05, seed 1. Weights file:
  int32 magic 0x53524431, int32 nf, int32 C=2, int32 0;
  float32 mu[nf], sd[nf], W[nf], b.  Predict class 1 iff (f-mu)/sd . W + b > 0."""
import json, struct, sys

import numpy as np

SEED, STEPS, LR, POSW = 1, 3000, 0.05, 3.0
NF = 7


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(V):
    n, d = V.shape
    t = np.arange(d, dtype=np.float64)
    f1 = np.abs(np.diff(V, 2, axis=1)).max(axis=1)
    f6 = np.abs(np.diff(V, axis=1)).max(axis=1)
    f2 = V[:, d // 2:].mean(axis=1) - V[:, : d // 2].mean(axis=1)
    tm = t.mean()
    ts = ((t - tm) ** 2).sum()
    slope = ((V - V.mean(axis=1, keepdims=True)) * (t - tm)).sum(axis=1) / ts
    icept = V.mean(axis=1) - slope * tm
    resid = V - (icept[:, None] + slope[:, None] * t)
    f3 = np.abs(resid).max(axis=1)
    f5 = resid.std(axis=1)
    s = resid > 0
    zc = (s[:, 1:] != s[:, :-1]).astype(np.float64)
    h = d // 2
    f4 = np.abs(zc[:, h - 1:].sum(axis=1) - zc[:, : h - 1].sum(axis=1))
    th = np.arange(h, dtype=np.float64)
    s1 = ((V[:, :h] - V[:, :h].mean(axis=1, keepdims=True)) * (th - th.mean())).sum(axis=1) / ((th - th.mean()) ** 2).sum()
    s2 = ((V[:, h:] - V[:, h:].mean(axis=1, keepdims=True)) * (th - th.mean())).sum(axis=1) / ((th - th.mean()) ** 2).sum()
    f7 = np.abs(s2 - s1)
    return np.stack([f1, f2, f3, f4, f5, f6, f7], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    F = features(V)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = np.clip((F - mu) / sd, -6.0, 6.0)
    w = np.zeros(NF)
    b = 0.0
    m = np.zeros(NF + 1)
    v = np.zeros(NF + 1)
    n = len(y)
    sw = np.where(y > 0, POSW, 1.0)
    sw = sw * (n / sw.sum())
    for t in range(1, STEPS + 1):
        z = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-z))
        g = (p - y) * sw / n
        gw = Z.T @ g
        gb = g.sum()
        gr = np.concatenate([gw, [gb]])
        m = 0.9 * m + 0.1 * gr
        v = 0.999 * v + 0.001 * gr * gr
        mh = m / (1 - 0.9 ** t)
        vh = v / (1 - 0.999 ** t)
        upd = LR * mh / (np.sqrt(vh) + 1e-8)
        w -= upd[:NF]
        b -= upd[NF]
    out = struct.pack("<4i", 0x53524431, NF, 2, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Structured residual detector: ./infer weights.bin in.rec N
 * Recomputes the 7 features of train.py per 64-byte window and thresholds a
 * weighted logistic score. Weights: int32 magic 0x53524431, nf, C(=2), 0;
 * float32 mu[nf], sd[nf], W[nf], b. Output: one byte per record, the class. */
#include <math.h>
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

/* least-squares slope of v[0..h-1] against t=0..h-1 */
static double slope_of(const double *v, int h) {
    double tm = (h - 1) / 2.0, num = 0.0, den = 0.0, vm = 0.0;
    for (int i = 0; i < h; i++) vm += v[i];
    vm /= h;
    for (int i = 0; i < h; i++) { num += (v[i] - vm) * ((double)i - tm); den += ((double)i - tm) * ((double)i - tm); }
    return num / den;
}

static void compute_features(const unsigned char *x, int d, double *f) {
    double v[512];
    if (d > 512) d = 512;
    for (int i = 0; i < d; i++) v[i] = x[i] * (8.0 / 255.0) - 4.0;
    double f1 = 0.0, f6 = 0.0;
    for (int i = 0; i + 2 < d; i++) {
        double s = fabs(v[i + 2] - 2.0 * v[i + 1] + v[i]);
        if (s > f1) f1 = s;
    }
    for (int i = 0; i + 1 < d; i++) {
        double s = fabs(v[i + 1] - v[i]);
        if (s > f6) f6 = s;
    }
    int h = d / 2, hh = d - h;
    double m1 = 0.0, m2 = 0.0;
    for (int i = 0; i < h; i++) m1 += v[i];
    for (int i = h; i < d; i++) m2 += v[i];
    m1 /= h; m2 /= hh;
    double f2 = m2 - m1;
    double tm = (d - 1) / 2.0, ts = 0.0, vm = 0.0;
    for (int i = 0; i < d; i++) vm += v[i];
    vm /= d;
    for (int i = 0; i < d; i++) ts += ((double)i - tm) * ((double)i - tm);
    double slope = 0.0;
    for (int i = 0; i < d; i++) slope += (v[i] - vm) * ((double)i - tm);
    slope /= ts;
    double icept = vm - slope * tm;
    double f3 = 0.0, ss = 0.0;
    int zc[512];
    double s1 = slope_of(v, h), s2 = slope_of(v + h, hh);
    for (int i = 0; i < d; i++) {
        double r = v[i] - (icept + slope * (double)i);
        if (fabs(r) > f3) f3 = fabs(r);
        ss += r * r;
        zc[i] = r > 0.0;
    }
    double f5 = sqrt(ss / d);
    int c1 = 0, c2 = 0;
    for (int i = 1; i < h; i++) c1 += (zc[i] != zc[i - 1]);
    for (int i = h + 1; i < d; i++) c2 += (zc[i] != zc[i - 1]);
    double f4 = fabs((double)c2 - (double)c1);
    f[0] = f1; f[1] = f2; f[2] = f3; f[3] = f4; f[4] = f5; f[5] = f6; f[6] = fabs(s2 - s1);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    if (N < 0) { fprintf(stderr, "bad N\n"); return 2; }
    float *wbuf = (float *)slurp(argv[1], &nw);
    if (nw < 16 || (nw & 3) || *(int32_t *)wbuf != 0x53524431) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf = (int32_t)wbuf[1];
    if (nf < 1 || nf > 64 || nw != 16 + 4L * (3L * nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = wbuf + 4, *sd = mu + nf, *W = sd + nf;
    float bias = W[nf];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char pred = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < 8 || k > 512) { fprintf(stderr, "item %ld has %u bytes\n", i, k); return 3; }
        double f[64];
        compute_features(xi, (int)k, f);
        double z = bias;
        for (int j = 0; j < nf; j++) {
            double s = (f[j] - (double)mu[j]) / ((double)sd[j] != 0.0f ? (double)sd[j] : 1.0f);
            if (s > 6.0) s = 6.0;
            if (s < -6.0) s = -6.0;
            z += s * (double)W[j];
        }
        pred = (z > 0.0) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```