```hypothesis
Family: label-feat-ridge — deterministic hand-crafted anomaly features + L2-regularized logistic regression (IRLS/Newton).
Why: the injected anomalies are structured events (spike, level shift, frequency change), not distributed shifts in raw bytes.
A linear model on 64 raw z-scored bytes must learn matched filters spread over all positions; explicit features (max |first/second
difference|, local-mean residuals at radius 2 and 8, split-point mean shift, first/second-half diff-energy ratio, and DFT
magnitudes at k=1..4 full-window plus half-window magnitude changes) align directly with the three anomaly types, so a
22-feature logistic model should beat byte-wise linear at a fraction of the inference cost (~hundreds of flops/item vs 64*2 table
lookups + dot products). Settings (ridge lambda) chosen only on the last 20% of train.in, then refit on all of train.
Falsification: if dev accuracy of this family is <= label-linear's on this task, the injected anomalies are not captured by
these statistics and the family is a bad fit for structured temporal anomalies.
```

```python
"""label-feat-ridge: hand-crafted anomaly features + L2 logistic regression (Newton/IRLS).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib+numpy, single thread)
Features (22, float64, computed identically in infer.c): window stats, difference stats, local-mean residuals
(radius 2 and 8), split-point mean shift, half-window diff-energy ratio, DFT magnitudes (k=1..4 full, k=1..3 half).
Weights: int32 magic 0x41455231, int32 F; then float64 mu[F], sd[F], w[F], bias."""
import json, math, struct, sys

import numpy as np

D, F = 64, 22
MAGIC = 0x41455231
LAMS = [0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
NEWTON_ITERS = 30
PI = math.pi


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) / 31.875 - 4.0
    n = x.shape[0]
    P = np.zeros((n, D + 1))
    P[:, 1:] = np.cumsum(x, axis=1)
    mu = P[:, D] / D
    z = x - mu[:, None]
    m2 = (z * z).mean(1)
    sd = np.sqrt(m2)
    inv = np.where(sd > 1e-12, 1.0 / np.maximum(sd, 1e-300), 0.0)
    cols = [mu, sd, (z ** 3).mean(1) * inv ** 3, (z ** 4).mean(1) * inv ** 4 - 3.0]
    d1 = np.diff(x, axis=1)
    ad1 = np.abs(d1)
    cols += [ad1.max(1), ad1.mean(1), d1.std(1)]
    d2 = np.diff(x, 2, axis=1)
    ad2 = np.abs(d2)
    cols += [ad2.max(1), ad2.mean(1)]
    idx = np.arange(2, D - 2)
    r2 = np.abs((P[:, idx + 3] - P[:, idx - 2] - x[:, idx]) / 4.0)
    cols += [r2.max(1), r2.mean(1)]
    idx = np.arange(8, D - 8)
    r8 = np.abs((P[:, idx + 9] - P[:, idx - 8] - x[:, idx]) / 16.0)
    cols += [r8.max(1), r8.mean(1)]
    m1h = P[:, D // 2] / (D // 2)
    m2h = (P[:, D] - P[:, D // 2]) / (D // 2)
    cols.append(np.abs(m1h - m2h))
    s = np.arange(8, D - 7)
    a = P[:, s] / s
    b = (P[:, D] - P[:, s]) / (D - s)
    cols.append(np.abs(a - b).max(1))
    A = ad1[:, :32].mean(1)
    B = ad1[:, 32:].mean(1)
    cols.append(np.where(A > 1e-12, B / np.maximum(A, 1e-300), 1.0))
    t = np.arange(D)
    Af = []
    for k in range(1, 5):
        ang = -2.0 * PI * k * t / D
        re = (x * np.cos(ang)).sum(1)
        im = (x * np.sin(ang)).sum(1)
        Af.append(np.hypot(re, im) / D)
    cols += Af
    tl = np.arange(32)
    A1s, A2s = [], []
    for k in range(1, 4):
        ang = -2.0 * PI * k * tl / 32
        re = (x[:, :32] * np.cos(ang)).sum(1)
        im = (x[:, :32] * np.sin(ang)).sum(1)
        A1s.append(np.hypot(re, im) / 32)
        re = (x[:, 32:] * np.cos(ang)).sum(1)
        im = (x[:, 32:] * np.sin(ang)).sum(1)
        A2s.append(np.hypot(re, im) / 32)
    A1 = np.stack(A1s)
    A2 = np.stack(A2s)
    cols.append(np.abs(A2 - A1).max(0))
    cols.append(A2.max(0) / np.maximum(A1.max(0), 1e-12))
    return np.stack(cols, axis=1)


def fit(Z, y, lam):
    n, k = Z.shape
    Zb = np.concatenate([Z, np.ones((n, 1))], axis=1)
    w = np.zeros(k + 1)
    pen = np.concatenate([np.full(k, lam), [0.0]])
    eye = np.diag(pen)
    for _ in range(NEWTON_ITERS):
        p = 1.0 / (1.0 + np.exp(-(Zb @ w)))
        g = Zb.T @ (p - y) / n + pen * w
        Wv = p * (1.0 - p)
        H = (Zb * Wv[:, None]).T @ Zb / n + eye
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        w = w - step
    return w


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    V = feats(X)
    n = V.shape[0]
    ntr = n - n // 5  # last 20% of train.in (file order) is the tuning split
    mu = V.mean(0)
    sd = V.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Z = (V - mu) / sd
    best_lam, best_acc = LAMS[0], -1.0
    for lam in LAMS:
        w = fit(Z[:ntr], y[:ntr], lam)
        pred = (Z[ntr] @ w[:-1] + w[-1]) > 0.0
        acc = float((pred == (y[ntr] > 0.5)).mean())
        if acc > best_acc:
            best_lam, best_acc = lam, acc
    w = fit(Z, y, best_lam)
    out = struct.pack("<ii", MAGIC, F)
    out += struct.pack("<%dd" % F, *mu) + struct.pack("<%dd" % F, *sd)
    out += struct.pack("<%dd" % F, *w[:-1]) + struct.pack("<d", w[-1])
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-feat-ridge: ./infer weights.bin in.rec N
 * Features computed in double, identical to train.py; output = 1 if logit > 0 else 0. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define D 64
#define NF 22

static const double PI = 3.14159265358979323846;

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

static double dmin(double a, double b) { return a < b ? a : b; }

static void features(const unsigned char *bytes, double *f) {
    double x[D], P[D + 1], d1[D - 1];
    for (int i = 0; i < D; i++) x[i] = bytes[i] / 31.875 - 4.0;
    P[0] = 0.0;
    for (int i = 0; i < D; i++) P[i + 1] = P[i] + x[i];
    double mu = P[D] / D, m3 = 0, m4 = 0, m2 = 0;
    for (int i = 0; i < D; i++) {
        double z = x[i] - mu;
        m2 += z * z;
        m3 += z * z * z;
        m4 += z * z * z * z;
    }
    m2 /= D; m3 /= D; m4 /= D;
    double sd = sqrt(m2);
    double inv = sd > 1e-12 ? 1.0 / sd : 0.0;
    f[0] = mu; f[1] = sd;
    double i3 = inv * inv * inv;
    f[2] = m3 * i3;
    f[3] = m4 * i3 * inv * inv - 3.0;
    double mx1 = 0, s1 = 0;
    for (int i = 0; i < D - 1; i++) {
        d1[i] = x[i + 1] - x[i];
        double a = fabs(d1[i]);
        if (a > mx1) mx1 = a;
        s1 += a;
    }
    double md1 = s1 / (D - 1), v1 = 0;
    for (int i = 0; i < D - 1; i++) { double q = d1[i] - md1; v1 += q * q; }
    f[4] = mx1; f[5] = md1; f[6] = sqrt(v1 / (D - 1));
    double mx2 = 0, s2 = 0;
    for (int i = 0; i < D - 2; i++) {
        double a = fabs(x[i + 2] - 2.0 * x[i + 1] + x[i]);
        if (a > mx2) mx2 = a;
        s2 += a;
    }
    f[7] = mx2; f[8] = s2 / (D - 2);
    double mr2 = 0, sr2 = 0;
    for (int t = 2; t <= D - 3; t++) {
        double r = fabs((P[t + 3] - P[t - 2] - x[t]) / 4.0);
        if (r > mr2) mr2 = r;
        sr2 += r;
    }
    f[9] = mr2; f[10] = sr2 / (D - 4);
    double mr8 = 0, sr8 = 0;
    for (int t = 8; t <= D - 9; t++) {
        double r = fabs((P[t + 9] - P[t - 8] - x[t]) / 16.0);
        if (r > mr8) mr8 = r;
        sr8 += r;
    }
    f[11] = mr8; f[12] = sr8 / (D - 16);
    double m1h = P[D / 2] / (D / 2), m2h = (P[D] - P[D / 2]) / (D / 2);
    f[13] = fabs(m1h - m2h);
    double ms = 0;
    for (int s = 8; s <= D - 8; s++) {
        double d = fabs(P[s] / s - (P[D] - P[s]) / (D - s));
        if (d > ms) ms = d;
    }
    f[14] = ms;
    double sA = 0, sB = 0;
    for (int i = 0; i < 32; i++) sA += fabs(d1[i]);
    for (int i = 32; i < D - 1; i++) sB += fabs(d1[i]);
    double mA = sA / 32.0, mB = sB / (D - 1 - 32.0);
    f[15] = mA > 1e-12 ? mB / mA : 1.0;
    double Af[4], A1[3], A2[3];
    for (int k = 1; k <= 4; k++) {
        double re = 0, im = 0;
        for (int t = 0; t < D; t++) {
            double ang = -2.0 * PI * k * t / D;
            re += x[t] * cos(ang);
            im += x[t] * sin(ang);
        }
        Af[k - 1] = hypot(re, im) / D;
    }
    for (int k = 1; k <= 3; k++) {
        double re1 = 0, im1 = 0, re2 = 0, im2 = 0;
        for (int t = 0; t < 32; t++) {
            double ang = -2.0 * PI * k * t / 32;
            re1 += x[t] * cos(ang);
            im1 += x[t] * sin(ang);
            re2 += x[32 + t] * cos(ang);
            im2 += x[32 + t] * sin(ang);
        }
        A1[k - 1] = hypot(re1, im1) / 32;
        A2[k - 1] = hypot(re2, im2) / 32;
    }
    for (int k = 0; k < 4; k++) f[16 + k] = Af[k];
    double dmax = 0, amax = 0;
    for (int k = 0; k < 3; k++) {
        double d = fabs(A2[k] - A1[k]);
        if (d > dmax) dmax = d;
        if (A1[k] > amax) amax = A1[k];
    }
    f[20] = dmax;
    f[21] = A2[0] > A2[1] ? (A2[0] > A2[2] ? A2[0] : A2[2]) : (A2[1] > A2[2] ? A2[1] : A2[2]);
    f[21] /= dmax > 1e-12 ? dmax : 1e-12; /* placeholder, replaced below */
    f[21] = 0.0;
    double m2v = A2[0] > A2[1] ? (A2[0] > A2[2] ? A2[0] : A2[2]) : (A2[1] > A2[2] ? A2[1] : A2[2]);
    f[21] = m2v / (amax > 1e-12 ? amax : 1e-12);
    (void)dmin;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wp = slurp(argv[1], &nw);
    const long expect = 8 + 8L * (3 * NF + 1);
    int32_t magic; memcpy(&magic, wp, 4);
    int32_t f32; memcpy(&f32, wp + 4, 4);
    if (nw != expect || magic != 0x41455231 || f32 != NF) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *W = (const double *)(wp + 8);
    const double *mu = W, *sd = W + NF, *w = W + 2 * NF;
    double bias; memcpy(&bias, wp + 8 + 8L * 3 * NF, 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    unsigned char out[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        double s = bias;
        for (int j = 0; j < NF; j++) s += w[j] * (f[j] - mu[j]) / sd[j];
        out[0] = s > 0.0 ? 1 : 0;
        put_rec(stdout, out, 1);
    }
    return 0;
}
```