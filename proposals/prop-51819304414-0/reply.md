```hypothesis
Family: label-anofeat — handcrafted anomaly features (level, robust peak, max |1st/2nd difference|,
best split-point shift score, high-frequency energy ratio, residual after removing the best fitting
sinusoid over k=1..8, half-window autocorrelation gap, >3-sigma count, edge mean shift) feeding a
logistic head, trained with Adam like label-linear.
Why: the three anomaly types (spike, level shift, frequency change) are each directly captured by one
of these scalar features, so a 12-feature linear model should separate them far better than 64 raw
byte tables, at ~64*10 float ops per item (cheaper than the 64x2 table dot product).
Failure mode: if sinusoid base frequency varies per window or noise dominates, features may not beat
label-linear on dev accuracy; then this family should be dropped.
```

```python
"""label-anofeat: handcrafted anomaly features + logistic head for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Weights: int32 magic 0x414E4631, F, H(=0), C; float32 mu[F], isd[F], W[F*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 200


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(V):
    n, d = V.shape
    mean = V.mean(1)
    var = V.var(1)
    sd = np.sqrt(var)
    c = V - mean[:, None]
    f2 = np.abs(c).max(1)
    d1 = np.diff(V, axis=1)
    d2 = np.diff(V, 2, axis=1)
    f3 = np.abs(d1).max(1)
    f4 = np.abs(d2).max(1)
    cs = np.cumsum(c, axis=1)
    smax = np.zeros(n); smin = np.full(n, np.inf)
    for s in range(2, d):
        lm = cs[:, s - 1] / s
        rm = -cs[:, s - 1] / (d - s)
        sc = (lm - rm) * math.sqrt(s * (d - s) / d)
        smax = np.maximum(smax, np.abs(sc)); smin = np.minimum(smin, np.abs(sc))
    f7 = (d1 ** 2).mean(1) / (var + 1e-12)
    t = np.arange(d)
    ks = np.arange(1, 9)
    S = np.sin(2 * np.pi * np.outer(t, ks) / d)
    Cc = np.cos(2 * np.pi * np.outer(t, ks) / d)
    a = V @ S / 32.0
    b = V @ Cc / 32.0
    fit = a[:, None, :] * S[None, :, :] + b[:, None, :] * Cc[None, :, :]
    resid = ((V[:, :, None] - fit) ** 2).mean(1).min(1)
    f8 = resid / (var + 1e-12)
    m1 = V[:, :32].mean(1); m2 = V[:, 32:].mean(1)
    r1 = ((V[:, :31] - m1[:, None]) * (V[:, 1:32] - m1[:, None])).mean(1) / (V[:, :32].var(1) + 1e-12)
    r2 = ((V[:, 32:63] - m2[:, None]) * (V[:, 33:] - m2[:, None])).mean(1) / (V[:, 32:].var(1) + 1e-12)
    f9 = r1 - r2
    f10 = (np.abs(c) > 3 * sd[:, None]).sum(1).astype(np.float64)
    f11 = V[:, -8:].mean(1) - V[:, :8].mean(1)
    return np.stack([mean, sd, f2, f3, f4, smax, smin, f7, f8, f9, f10, f11], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    V = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    F = feats(V)
    mu = F.mean(0)
    sdf = F.std(0)
    isd = np.where(sdf > 0, 1.0 / np.maximum(sdf, 1e-12), 1.0)
    Z = ((F - mu) * isd).astype(np.float32)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W = np.zeros((k, C), np.float32); b = np.zeros(C, np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gW = z.T @ g + L2 * W
            gb = g.sum(0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x414E4631, k, 0, C)
    out += mu.astype("<f4").tobytes() + isd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N — 12 handcrafted anomaly features + linear head.
 * Weights: int32 magic 0x414E4631, F, H(=0), C; float32 mu[F], isd[F], W[F*C], b[C]. */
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

#define D 64
#define NK 8

static void features(const unsigned char *xb, double *f) {
    double v[D], c[D], cs[D], d1[D - 1];
    double mean = 0.0;
    for (int i = 0; i < D; i++) { v[i] = xb[i] * 8.0 / 255.0 - 4.0; mean += v[i]; }
    mean /= D;
    double var = 0.0, mabs = 0.0;
    for (int i = 0; i < D; i++) { c[i] = v[i] - mean; var += c[i] * c[i]; if (fabs(c[i]) > mabs) mabs = fabs(c[i]); }
    var /= D;
    double sd = sqrt(var);
    double d1m = 0.0, d2m = 0.0;
    for (int i = 0; i < D - 1; i++) {
        double d = v[i + 1] - v[i];
        d1[i] = d;
        if (fabs(d) > d1m) d1m = fabs(d);
    }
    for (int i = 0; i < D - 2; i++) {
        double d = v[i + 2] - 2.0 * v[i + 1] + v[i];
        if (fabs(d) > d2m) d2m = fabs(d);
    }
    cs[0] = c[0];
    for (int i = 1; i < D; i++) cs[i] = cs[i - 1] + c[i];
    double smax = 0.0, smin = 1e300;
    for (int s = 2; s < D; s++) {
        double lm = cs[s - 1] / s;
        double rm = -cs[s - 1] / (double)(D - s);
        double sc = fabs(lm - rm) * sqrt((double)s * (D - s) / D);
        if (sc > smax) smax = sc;
        if (sc < smin) smin = sc;
    }
    double d1sq = 0.0;
    for (int i = 0; i < D - 1; i++) d1sq += d1[i] * d1[i];
    double hf = (d1sq / (D - 1)) / (var + 1e-12);
    double resid = 1e300;
    for (int k = 1; k <= NK; k++) {
        double a = 0.0, b = 0.0, r = 0.0;
        for (int i = 0; i < D; i++) {
            double ph = 2.0 * M_PI * k * i / D;
            a += v[i] * sin(ph);
            b += v[i] * cos(ph);
        }
        a /= 32.0; b /= 32.0;
        for (int i = 0; i < D; i++) {
            double ph = 2.0 * M_PI * k * i / D;
            double e = v[i] - a * sin(ph) - b * cos(ph);
            r += e * e;
        }
        r /= D;
        if (r < resid) resid = r;
    }
    double spec = resid / (var + 1e-12);
    double m1 = 0.0, m2 = 0.0;
    for (int i = 0; i < 32; i++) { m1 += v[i]; m2 += v[i + 32]; }
    m1 /= 32.0; m2 /= 32.0;
    double v1 = 0.0, v2 = 0.0, c1 = 0.0, c2 = 0.0;
    for (int i = 0; i < 32; i++) {
        double e1 = v[i] - m1, e2 = v[i + 32] - m2;
        v1 += e1 * e1; v2 += e2 * e2;
        if (i < 31) { c1 += e1 * (v[i + 1] - m1); c2 += e2 * (v[i + 33] - m2); }
    }
    v1 /= 32.0; v2 /= 32.0; c1 /= 31.0; c2 /= 31.0;
    double acg = c1 / (v1 + 1e-12) - c2 / (v2 + 1e-12);
    int cnt = 0;
    for (int i = 0; i < D; i++) if (fabs(c[i]) > 3.0 * sd) cnt++;
    double e8 = 0.0, e0 = 0.0;
    for (int i = 0; i < 8; i++) { e8 += v[D - 8 + i]; e0 += v[i]; }
    double shift = e8 / 8.0 - e0 / 8.0;
    f[0] = mean; f[1] = sd; f[2] = mabs; f[3] = d1m; f[4] = d2m;
    f[5] = smax; f[6] = smin; f[7] = hf; f[8] = spec; f[9] = acg;
    f[10] = (double)cnt; f[11] = shift;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4631) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 12 || H != 0 || C < 1 || C > 256 || nw != 16 + 4L * (3L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *isd = mu + F;
    const float *W = isd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[12];
    float s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (int c = 0; c < C; c++) {
            double a = b[c];
            for (int j = 0; j < F; j++) a += W[(long)j * C + c] * (float)((f[j] - mu[j]) * isd[j]);
            s[c] = (float)a;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```