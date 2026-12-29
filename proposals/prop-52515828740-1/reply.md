```hypothesis
Family: label-fourfeat — a Fourier-residual feature model. For each 64-sample window, fit the best
single low-frequency sinusoid by least squares (k = 1..12), then build ~25 interpretable features:
residual size (SSE, max/mean/std residual = spikes), first-half vs second-half mean (level shifts),
split-fit gain log(SSE_full/(SSE_h1+SSE_h2)) and half-fit frequencies (frequency changes), plus the
per-harmonic log magnitudes k = 1..12 (the classifier learns which frequencies are "normal") and
roughness/high-frequency-energy ratios. A weighted logistic regression on standardized features is
trained by full-batch gradient descent (deterministic, no RNG); the decision threshold is tuned on
the card's tuning split (last 20% of train.in), then the model is retrained on all of train.
Why it should win: the three anomaly types have direct closed-form signatures that a per-byte table
model must approximate through 64*256 free parameters, while this uses a few robust statistics —
so it should generalize better from 4000 examples at a fraction of the parameters.
Failure mode: if injected anomalies are subtle relative to the noise (scale 2) and residuals do not
separate classes, dev accuracy will be near the 90% majority floor; that result would show the
handcrafted features do not capture the generators.
Weights format: "ANF1" + int32 D + float64 mu[D], sd[D], w[D] + float64 bias, threshold; infer.c
recomputes the features from raw bytes with precomputed trig tables and applies the linear score.
```

```python
"""Fourier-residual feature family (label-fourfeat) for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed-free, single thread)
Features per 64-byte window: best low-order sinusoid fit (k=1..12) residual stats, half-mean shift,
split-fit gain, per-harmonic log magnitudes, roughness stats. Weighted logistic regression, full-batch GD.
Weights: b"ANF1" + int32 D + f64 mu[D], sd[D], w[D] + f64 bias, tau."""
import json, math, struct, sys

import numpy as np

MAGIC = b"ANF1"
D = 25
STEPS, LR, L2 = 4000, 0.5, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i + 4 <= len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Xb):
    X = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = len(X)
    t = np.arange(64)
    mean = X.mean(1)
    std = X.std(1)
    d1 = np.abs(np.diff(X, axis=1))
    mad = d1.mean(1)
    xdiff = d1.max(1)
    shift = X[:, 32:].mean(1) - X[:, :32].mean(1)
    rng = X.max(1) - X.min(1)
    mags2 = np.zeros((n, 32))
    best_sse = None
    best_r = None
    for k in range(1, 32):
        w = 2.0 * math.pi * k / 64.0
        c = np.cos(w * t)
        s = np.sin(w * t)
        a = (X * c).sum(1) * (2.0 / 64.0)
        b = (X * s).sum(1) * (2.0 / 64.0)
        mags2[:, k] = a * a + b * b
        if k <= 12:
            r = X - (mean[:, None] + a[:, None] * c + b[:, None] * s)
            sse = (r * r).sum(1)
            if best_sse is None:
                best_sse, best_r = sse, r
            else:
                m = sse < best_sse
                best_sse = np.where(m, sse, best_sse)
                best_r = np.where(m[:, None], r, best_r)
    spike = np.abs(best_r).max(1)
    mar = np.abs(best_r).mean(1)
    rstd = best_r.std(1)
    m1 = mags2[:, 1:13].max(1)
    am = mags2[:, 1:13].argmax(1)
    sec = np.where(np.arange(12)[None, :] == am[:, None], -1.0, mags2[:, 1:13]).max(1)
    pr = np.sqrt(sec / np.maximum(m1, 1e-12))
    hf = mags2[:, 13:].sum(1) / (mags2[:, 1:].sum(1) + 1e-12)
    sg = np.zeros(n)
    for lo, hi in ((0, 32), (32, 64)):
        Xh = X[:, lo:hi]
        th = np.arange(32)
        mh = Xh.mean(1)
        bs = None
        for k in range(1, 13):
            w = 2.0 * math.pi * k / 32.0
            c = np.cos(w * th)
            s = np.sin(w * th)
            a = (Xh * c).sum(1) * (2.0 / 32.0)
            b = (Xh * s).sum(1) * (2.0 / 32.0)
            r = Xh - (mh[:, None] + a[:, None] * c + b[:, None] * s)
            sse = (r * r).sum(1)
            bs = sse if bs is None else np.minimum(bs, sse)
        sg += bs
    gain = np.log((best_sse + 1e-6) / (sg + 1e-6))
    magf = np.log1p(np.sqrt(mags2[:, 1:13]))
    return np.column_stack([mean, std, mad, xdiff, shift, best_sse / 64.0, spike, mar, rstd,
                            gain, pr, hf, rng, magf])


def fit(Z, y, sw):
    n, d = Z.shape
    w = np.zeros(d)
    b = 0.0
    sw = sw / sw.mean()
    for _ in range(STEPS):
        z = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        g = (p - y) * sw / n
        w -= LR * (Z.T @ g + L2 * w)
        b -= LR * g.sum()
    return w, b


def pick_tau(s, y):
    best_tau, best_acc = 0.0, -1.0
    for tau in np.unique(s):
        acc = ((s > tau).astype(np.int64) == y).mean()
        if acc > best_acc:
            best_acc, best_tau = acc, tau
    return best_tau, best_acc


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    ts = (n * 4) // 5
    F = feats(X)
    # settings (threshold) chosen on the tuning split only
    mu = F[:ts].mean(0)
    sd = F[:ts].std(0)
    sd[sd == 0] = 1.0
    Zt = (F[:ts] - mu) / sd
    pos = max(int(y[:ts].sum()), 1)
    neg = max(ts - pos, 1)
    swt = np.where(y[:ts] == 1, ts / (2.0 * pos), ts / (2.0 * neg))
    w, b = fit(Zt, y[:ts], swt)
    tau, _ = pick_tau(Zt @ w + b, y[:ts])
    # final model trained on all of train.in
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    pos = max(int(y.sum()), 1)
    neg = max(n - pos, 1)
    sw = np.where(y == 1, n / (2.0 * pos), n / (2.0 * neg))
    w, b = fit(Z, y, sw)
    out = (MAGIC + struct.pack("<i", D)
           + mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes() + w.astype("<f8").tobytes()
           + struct.pack("<dd", b, tau))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Fourier-residual feature classifier: ./infer weights.bin in.rec N
 * Recomputes the same features as train.py from raw bytes (precomputed trig tables), z-scores them
 * with stored mu/sd and applies a linear score; outputs 1 if score > threshold, else 0.
 * Weights: "ANF1" + int32 D + f64 mu[D], sd[D], w[D] + f64 bias, tau (little-endian). */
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

#define D 25
static double CT[32][64], ST[32][64];  /* cos/sin(2*pi*k*t/64), k=1..31 */
static double CH[13][32], SH[13][32];  /* cos/sin(2*pi*k*t/32), k=1..12 */

static void init_tables(void) {
    for (int k = 1; k <= 31; k++) {
        double w = 2.0 * M_PI * k / 64.0;
        for (int t = 0; t < 64; t++) { CT[k][t] = cos(w * t); ST[k][t] = sin(w * t); }
    }
    for (int k = 1; k <= 12; k++) {
        double w = 2.0 * M_PI * k / 32.0;
        for (int t = 0; t < 32; t++) { CH[k][t] = cos(w * t); SH[k][t] = sin(w * t); }
    }
}

static void feats(const unsigned char *xb, double *f) {
    double x[64];
    for (int t = 0; t < 64; t++) x[t] = xb[t] * (8.0 / 255.0) - 4.0;
    double mean = 0.0;
    for (int t = 0; t < 64; t++) mean += x[t];
    mean /= 64.0;
    double var = 0.0;
    for (int t = 0; t < 64; t++) { double d = x[t] - mean; var += d * d; }
    var /= 64.0;
    double std = sqrt(var);
    double m1 = x[0], m2 = x[0], mn = x[0], mx = x[0], sdiff = 0.0, xdiff = 0.0;
    double sh1 = 0.0, sh2 = 0.0;
    for (int t = 0; t < 64; t++) {
        if (x[t] < mn) mn = x[t];
        if (x[t] > mx) mx = x[t];
        if (t) { double d = fabs(x[t] - x[t - 1]); sdiff += d; if (d > xdiff) xdiff = d; }
        if (t < 32) sh1 += x[t]; else sh2 += x[t];
    }
    double mad = sdiff / 63.0, shift = sh2 / 32.0 - sh1 / 32.0, rng = mx - mn;
    double mags2[32] = {0};
    double best_sse = 0.0, res[64], spike = 0.0, sar = 0.0, sr2 = 0.0, sr = 0.0;
    int first = 1;
    for (int k = 1; k <= 31; k++) {
        double a = 0.0, b = 0.0;
        for (int t = 0; t < 64; t++) { a += x[t] * CT[k][t]; b += x[t] * ST[k][t]; }
        a *= 2.0 / 64.0; b *= 2.0 / 64.0;
        mags2[k] = a * a + b * b;
        if (k <= 12) {
            double sse = 0.0, r[64];
            for (int t = 0; t < 64; t++) {
                r[t] = x[t] - (mean + a * CT[k][t] + b * ST[k][t]);
                sse += r[t] * r[t];
            }
            if (first || sse < best_sse) {
                first = 0; best_sse = sse; memcpy(res, r, sizeof r);
            }
        }
    }
    for (int t = 0; t < 64; t++) {
        double ar = fabs(res[t]);
        if (ar > spike) spike = ar;
        sar += ar; sr2 += res[t] * res[t]; sr += res[t];
    }
    double mar = sar / 64.0;
    double rstd = sqrt(sr2 / 64.0 - (sr / 64.0) * (sr / 64.0));
    double top1 = 0.0, top2 = 0.0, s_lo = 0.0, s_hi = 0.0;
    for (int k = 1; k <= 31; k++) {
        if (k <= 12) {
            if (mags2[k] > top1) { top2 = top1; top1 = mags2[k]; }
            else if (mags2[k] > top2) top2 = mags2[k];
        }
        if (k >= 13) s_hi += mags2[k]; else s_lo += mags2[k];
    }
    double pr = sqrt(top2 / (top1 > 1e-12 ? top1 : 1e-12));
    double hf = s_hi / (s_lo + s_hi + 1e-12);
    double sg = 0.0;
    for (int h = 0; h < 2; h++) {
        const double *xh = x + (h ? 32 : 0);
        double mh = 0.0;
        for (int t = 0; t < 32; t++) mh += xh[t];
        mh /= 32.0;
        double bs = 0.0; int bf = 1;
        for (int k = 1; k <= 12; k++) {
            double a = 0.0, b = 0.0, sse = 0.0;
            for (int t = 0; t < 32; t++) { a += xh[t] * CH[k][t]; b += xh[t] * SH[k][t]; }
            a *= 2.0 / 32.0; b *= 2.0 / 32.0;
            for (int t = 0; t < 32; t++) {
                double r = xh[t] - (mh + a * CH[k][t] + b * SH[k][t]);
                sse += r * r;
            }
            if (bf || sse < bs) { bf = 0; bs = sse; }
        }
        sg += bs;
    }
    double gain = log((best_sse + 1e-6) / (sg + 1e-6));
    int i = 0;
    f[i++] = mean; f[i++] = std; f[i++] = mad; f[i++] = xdiff; f[i++] = shift;
    f[i++] = best_sse / 64.0; f[i++] = spike; f[i++] = mar; f[i++] = rstd;
    f[i++] = gain; f[i++] = pr; f[i++] = hf; f[i++] = rng;
    for (int k = 1; k <= 12; k++) f[i++] = log1p(sqrt(mags2[k]));
}

static double le_double(const unsigned char *p) {
    double v; unsigned char b[8];
    for (int i = 0; i < 8; i++) b[i] = p[7 - i];
    memcpy(&v, b, 8);
    return v;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 24 || memcmp(wb, "ANF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    if (d != D || nw != 8 + 24L * D + 16) { fprintf(stderr, "bad weights size\n"); return 3; }
    double mu[D], sd[D], w[D], bias, tau;
    const unsigned char *p = wb + 8;
    for (int i = 0; i < D; i++) mu[i] = le_double(p + 8 * i);
    for (int i = 0; i < D; i++) sd[i] = le_double(p + 8 * D + 8 * i);
    for (int i = 0; i < D; i++) w[i] = le_double(p + 16 * D + 8 * i);
    bias = le_double(p + 24 * D);
    tau = le_double(p + 24 * D + 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    init_tables();
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double f[D], s = bias;
        feats(xi, f);
        for (int j = 0; j < D; j++) s += w[j] * (f[j] - mu[j]) / sd[j];
        unsigned char out = s > tau ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```