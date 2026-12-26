```hypothesis
Family: label-anom-feats — feature-based detector. Instead of learning from raw bytes, extract 10
handcrafted time-series features per 64-sample window that directly target the three injected anomaly
types in the card: spike (max |first diff|, max |second diff|, max neighbor residual, max dev from mean),
level shift (max |mean-after − mean-before| over 8 split points, half-mean difference), frequency change
(zero-crossing-rate and lag-1 autocorrelation difference between halves, mean-abs-deviation and std
difference between halves). Train a standardized logistic regression (Adam, deterministic) on these
features. Raw-byte linear models (label-linear) must approximate these nonlinear window statistics with
256-entry-per-byte lookup tables and cannot represent "max over position" well; a max-abs-spike feature
alone should separate most spike windows. Expect clearly higher dev accuracy than label-linear at much
lower cost (O(64) arithmetic per item, ~40 floats of weights). Failure mode: if the sinusoid phase
dominates the features so anomalies are not separable in this 10-d space, dev accuracy will be near the
majority floor (~0.90) or below label-linear, which would falsify the hypothesis.
```

```python
"""label-anom-feats: handcrafted anomaly features + standardized logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
10 features per 64-byte window (see features()), z-scored on train, Adam full-batch logistic, L2 1e-3.
Weights: int32 magic 0x31464146, F=10, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

F = 10
MAGIC = 0x31464146
SEED, LR, L2, ITERS = 1, 0.05, 1e-3, 600


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Xb):
    x = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = x.shape
    m = x.mean(axis=1, keepdims=True)
    dx = np.diff(x, axis=1)
    d2 = np.diff(x, n=2, axis=1)
    nr = x[:, 1:-1] - (x[:, :-2] + x[:, 2:]) / 2.0
    cs = np.cumsum(x, axis=1)
    tot = cs[:, -1:]
    splits = np.arange(8, 56, 8)
    pre = cs[:, splits - 1]
    post = tot - pre
    f_split = np.abs(post / (d - splits)[None, :] - pre / splits[None, :]).max(axis=1)
    h1, h2 = x[:, :d // 2], x[:, d // 2:]
    s1, s2 = cs[:, d // 2 - 1], tot - cs[:, d // 2 - 1]
    m1, m2 = s1 / (d // 2), s2 / (d - d // 2)
    c1 = h1 - m1[:, None]
    c2 = h2 - m2[:, None]
    zcr1 = (np.diff(np.sign(c1), axis=1) != 0).mean(axis=1)
    zcr2 = (np.diff(np.sign(c2), axis=1) != 0).mean(axis=1)
    mad1 = np.abs(c1).mean(axis=1)
    mad2 = np.abs(c2).mean(axis=1)
    v1 = (c1 ** 2).mean(axis=1)
    v2 = (c2 ** 2).mean(axis=1)
    ac1 = (c1[:, :-1] * c1[:, 1:]).mean(axis=1) / np.maximum(v1, 1e-12)
    ac2 = (c2[:, :-1] * c2[:, 1:]).mean(axis=1) / np.maximum(v2, 1e-12)
    sd = x.std(axis=1)
    return np.stack([
        np.abs(dx).max(axis=1),
        np.abs(d2).max(axis=1),
        np.abs(x - m).max(axis=1),
        np.abs(nr).max(axis=1),
        f_split,
        np.abs(m2 - m1),
        np.abs(zcr1 - zcr2),
        np.abs(mad1 - mad2),
        np.abs(np.sqrt(v1) - np.sqrt(v2)) / np.maximum(sd, 1e-6),
        np.abs(ac1 - ac2),
    ], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(Xb)
    Fraw = features(Xb)
    mu, sd = Fraw.mean(axis=0), Fraw.std(axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Z = ((Fraw - mu) / sd).astype(np.float64)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    rng = np.random.default_rng(SEED)
    W = rng.normal(0, 0.01, (F, C))
    b = np.zeros(C)
    mw, vw = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(ITERS):
        s = Z @ W + b
        s = s - s.max(axis=1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(axis=0)
        t += 1
        mw = 0.9 * mw + 0.1 * gW; vw = 0.999 * vw + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, F, C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anom-feats: ./infer weights.bin in.rec N
 * Recomputes the 10 anomaly features per window (must match train.py), z-scores with stored
 * mu/sd, applies logistic weights, outputs the argmax class byte. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 10
#define MAGIC 0x31464146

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

static double aabs(double v) { return v < 0 ? -v : v; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGIC || hd[1] != F || hd[2] != 2 || hd[3] != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    if (nw != 16 + 4L * (F + F + F * 2 + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W = sd + F, *b = W + F * 2;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double v[64], c1[32], c2[32];
        double tot = 0, m1 = 0, m2 = 0;
        for (int j = 0; j < 64; j++) { v[j] = xi[j] * (8.0 / 255.0) - 4.0; tot += v[j]; if (j < 32) m1 += v[j]; else m2 += v[j]; }
        double mean = tot / 64.0; m1 /= 32.0; m2 /= 32.0;
        double f1 = 0, f2 = 0, f3 = 0, f4 = 0, f5 = 0;
        for (int j = 0; j < 63; j++) { double d = aabs(v[j + 1] - v[j]); if (d > f1) f1 = d; }
        for (int j = 0; j < 62; j++) { double d = aabs(v[j + 2] - 2 * v[j + 1] + v[j]); if (d > f2) f2 = d; }
        for (int j = 0; j < 64; j++) { double d = aabs(v[j] - mean); if (d > f3) f3 = d; }
        for (int j = 1; j < 63; j++) { double d = aabs(v[j] - (v[j - 1] + v[j + 1]) / 2.0); if (d > f4) f4 = d; }
        for (int s = 8; s <= 56; s += 8) {
            double pre = 0; for (int j = 0; j < s; j++) pre += v[j];
            double post = tot - pre;
            double d = aabs(post / (64 - s) - pre / s);
            if (d > f5) f5 = d;
        }
        double f6 = aabs(m2 - m1);
        for (int j = 0; j < 32; j++) { c1[j] = v[j] - m1; c2[j] = v[j + 32] - m2; }
        double z1 = 0, z2 = 0;
        for (int j = 0; j < 31; j++) { if ((c1[j] > 0) != (c1[j + 1] > 0)) z1++; if ((c2[j] > 0) != (c2[j + 1] > 0)) z2++; }
        double f7 = aabs(z1 / 31.0 - z2 / 31.0);
        double mad1 = 0, mad2 = 0, vv1 = 0, vv2 = 0, ac1 = 0, ac2 = 0;
        for (int j = 0; j < 32; j++) { mad1 += aabs(c1[j]); mad2 += aabs(c2[j]); vv1 += c1[j] * c1[j]; vv2 += c2[j] * c2[j]; }
        mad1 /= 32.0; mad2 /= 32.0; vv1 /= 32.0; vv2 /= 32.0;
        for (int j = 0; j < 31; j++) { ac1 += c1[j] * c1[j + 1]; ac2 += c2[j] * c2[j + 1]; }
        ac1 = (ac1 / 31.0) / (vv1 > 1e-12 ? vv1 : 1e-12);
        ac2 = (ac2 / 31.0) / (vv2 > 1e-12 ? vv2 : 1e-12);
        double sdv = 0; for (int j = 0; j < 64; j++) { double d = v[j] - mean; sdv += d * d; }
        sdv = sqrt(sdv / 64.0);
        double f8 = aabs(mad1 - mad2);
        double f9 = aabs(sqrt(vv1) - sqrt(vv2)) / (sdv > 1e-6 ? sdv : 1e-6);
        double f10 = aabs(ac1 - ac2);
        double fv[F] = {f1, f2, f3, f4, f5, f6, f7, f8, f9, f10};
        double s0 = b[0], s1 = b[1];
        for (int j = 0; j < F; j++) {
            double z = (fv[j] - (double)mu[j]) / ((double)sd[j] > 1e-9 ? (double)sd[j] : 1.0);
            s0 += z * (double)W[j * 2 + 0];
            s1 += z * (double)W[j * 2 + 1];
        }
        best = s1 > s0 ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```