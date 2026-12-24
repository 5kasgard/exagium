```hypothesis
Family: label-fourfit — a physically-motivated feature model for anomaly windows. Each 64-sample window is decoded back to levels, fitted with its dominant sinusoid (full window and each half separately via DFT), and 14 features are extracted: mean, std, residual-after-fit, dominant frequency and amplitude (full and per half), frequency mismatch between halves, max level shift over all split points, max second difference (spike detector), and peak/std ratio. These directly match the three injection types (spike, level shift, frequency change), so a simple logistic head on them should beat linear-on-bytes, which must learn the sinusoid basis itself. Cost: one 64-point correlation pass per item — cheaper per instruction than a table dot product over 64×256 entries. Falsification: if dev accuracy of the feature+logistic model does not exceed the label-linear baseline, the features are not capturing the injected anomaly types and the family should be dropped.
```
```python
"""label-fourfit: sinusoid-fit feature model for 64-sample anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (seed 1, deterministic, numpy only)
Decode bytes to levels, fit dominant sinusoid (full + halves), extract 14 features, standardize,
train logistic head with Adam. Weights: int32 magic 0x314C5446, int32 nf, then float32 mu[nf], sd[nf], w[nf], b."""
import json, math, struct, sys

import numpy as np

SEED, STEPS, LR, L2 = 1, 4000, 0.05, 1e-3
NF = 14


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = len(x)
    idx = np.arange(64)
    KS = np.arange(1, 32)
    Cf = np.cos(2 * np.pi * np.outer(idx, KS) / 64.0)
    Sf = np.sin(2 * np.pi * np.outer(idx, KS) / 64.0)
    idx2 = np.arange(32)
    KS2 = np.arange(1, 17)
    Ch = np.cos(2 * np.pi * np.outer(idx2, KS2) / 32.0)
    Sh = np.sin(2 * np.pi * np.outer(idx2, KS2) / 32.0)
    ar = np.arange(n)

    def fit(Xb, Cm, Sm, kmax):
        a = Xb @ Cm * (2.0 / Xb.shape[1])
        b = Xb @ Sm * (2.0 / Xb.shape[1])
        e = a * a + b * b
        k = np.argmax(e, axis=1)
        amp = 2.0 * np.sqrt(e[ar, k])
        rec = a[ar, k][:, None] * Cm[:, k] + b[ar, k][:, None] * Sm[:, k]
        r = Xb - rec
        return (k + 1) / float(kmax), amp, np.sqrt((r * r).mean(axis=1))

    m = x.mean(axis=1)
    sd = x.std(axis=1)
    xc = x - m[:, None]
    kf, af, rf = fit(xc, Cf, Sf, 31)
    k1, a1, r1 = fit(xc[:, :32], Ch, Sh, 16)
    k2, a2, r2 = fit(xc[:, 32:], Ch, Sh, 16)
    cs = np.cumsum(x, axis=1)
    tot = cs[:, -1]
    best = np.zeros(n)
    for s in range(8, 57):
        ml = cs[:, s - 1] / s
        mr = (tot - cs[:, s - 1]) / (64 - s)
        best = np.maximum(best, np.abs(ml - mr))
    d2 = np.abs(x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]).max(axis=1)
    peak = np.abs(xc).max(axis=1) / (sd + 1e-6)
    F = np.column_stack([m, sd, rf, kf, af, k1, r1, a1, k2, r2, a2, best, d2, peak])
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    n = len(Z)
    w = np.zeros(NF)
    b = 0.0
    mw = np.zeros(NF); vw = np.zeros(NF)
    mb = 0.0; vb = 0.0
    for t in range(1, STEPS + 1):
        z = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-z))
        g = (p - y) / n
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<2i", 0x314C5446, NF)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-fourfit infer: ./infer weights.bin in.rec N
 * Recomputes the 14 sinusoid-fit features per 64-byte window in float64, standardizes with stored
 * mu/sd, applies the logistic head, outputs one byte (1 if p > 0.5). Weights: int32 magic 0x314C5446,
 * int32 nf, float32 mu[nf], sd[nf], w[nf], b. Size is validated; no reads past buffers. */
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

#define NF 14

static void fit(double *x, int off, int len, int kmax, double *kout, double *amp, double *resid) {
    double best = -1.0, ba = 0, bb = 0; int bk = 1;
    for (int k = 1; k <= kmax; k++) {
        double a = 0, b = 0;
        for (int i = 0; i < len; i++) {
            double th = 2.0 * M_PI * k * i / (double)len;
            a += x[off + i] * cos(th);
            b += x[off + i] * sin(th);
        }
        a *= 2.0 / len; b *= 2.0 / len;
        double e = a * a + b * b;
        if (e > best) { best = e; ba = a; bb = b; bk = k; }
    }
    double s = 0;
    for (int i = 0; i < len; i++) {
        double th = 2.0 * M_PI * bk * i / (double)len;
        double r = x[off + i] - ba * cos(th) - bb * sin(th);
        s += r * r;
    }
    *kout = (double)bk / (double)kmax;
    *amp = 2.0 * sqrt(best);
    *resid = sqrt(s / len);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != 0x314C5446 || nf != NF) { fprintf(stderr, "bad weights\n"); return 3; }
    if (nw != 8 + 4L * (3 * nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8);
    const float *sd = mu + nf;
    const float *w = sd + nf;
    float bias; memcpy(&bias, w + nf, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[64], f[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *r = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double m = 0;
        for (int j = 0; j < 64; j++) { v[j] = r[j] * (8.0 / 255.0) - 4.0; m += v[j]; }
        m /= 64.0;
        double sdv = 0;
        for (int j = 0; j < 64; j++) { v[j] -= m; sdv += v[j] * v[j]; }
        sdv = sqrt(sdv / 64.0);
        double kf, af, rf, k1, a1, r1, k2, a2, r2;
        fit(v, 0, 64, 31, &kf, &af, &rf);
        fit(v, 0, 32, 16, &k1, &a1, &r1);
        fit(v, 32, 32, 16, &k2, &a2, &r2);
        double cs = 0, tot = 0;
        for (int j = 0; j < 64; j++) cs += v[j];
        tot = cs;
        double shift = 0;
        for (int s = 8; s <= 56; s++) {
            double csl = 0;
            for (int j = 0; j < s; j++) csl += v[j];
            double d = fabs(csl / s - (tot - csl) / (64 - s));
            if (d > shift) shift = d;
        }
        double spike = 0, peak = 0;
        for (int j = 1; j < 63; j++) {
            double d = fabs(v[j - 1] - 2 * v[j] + v[j + 1]);
            if (d > spike) spike = d;
        }
        for (int j = 0; j < 64; j++) {
            double a = fabs(v[j]);
            if (a > peak) peak = a;
        }
        f[0] = m; f[1] = sdv; f[2] = rf; f[3] = kf; f[4] = af;
        f[5] = k1; f[6] = r1; f[7] = a1; f[8] = k2; f[9] = r2; f[10] = a2;
        f[11] = shift; f[12] = spike; f[13] = peak / (sdv + 1e-6);
        double z = bias;
        for (int j = 0; j < NF; j++) {
            double sdj = sd[j] < 1e-9f ? 1.0 : (double)sd[j];
            z += (double)w[j] * ((f[j] - (double)mu[j]) / sdj);
        }
        double p = 1.0 / (1.0 + exp(-z));
        unsigned char out = p > 0.5 ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```