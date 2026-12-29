```hypothesis
Family: anostat — a hand-crafted robust-statistics feature set + tiny logistic head, trained in Python but computed in C at inference (no per-byte lookup tables).
Why: anomalies here are spikes (+-8 sd), level shifts (+6 sd) and frequency changes on a smooth sinusoid. A quadratic detrend residual (max |r|, top-8 |r|, skew/kurtosis), a sliding 8-vs-8 window mean-difference scan (shift), short-lag difference maxima (spikes), and a 16-bin Goertzel scan with first/second-half energy ratio at the dominant bin (freq change) separate all three anomaly types from clean windows almost linearly. With only ~24 standardized features, a convex logistic model on 4000 rows should approach the feat-mlp/sigfeat accuracy (~0.98) while infer costs a few thousand flops per item (one 3x64 + 64x3 projection, 16 Goertzel bins, a 49-point split scan) — cheaper than label-linear's 64x256 table walk.
Threshold is tuned on the card's tuning split (last 20% of train.in); the exported model retrains on all of train. Failure mode: if residual/spectral features do not separate the classes, accuracy will sit near the majority floor (0.895) and the family should be dropped.
```

```python
"""anostat: robust residual / shift / spectral statistics + logistic head for 64-byte
anomaly windows.  python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (no RNG).  Weights file: int32 magic 0x414E5331, d, F, 0; then float32
M[3*64] (detrend row coefficients), G[64*3] (detrend basis), mu[F], sd[F], w[F], beff
(bias already minus the tuned threshold; class 1 iff score > 0)."""
import json, math, struct, sys

import numpy as np

MAGIC, D, NF = 0x414E5331, 64, 24
L2, LR, ITERS = 1e-3, 0.05, 600
EPS = 1e-9


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def design():
    t = (np.arange(D) - (D - 1) / 2.0) / ((D - 1) / 2.0)
    T = np.stack([np.ones(D), t, t * t], 1)          # (64,3)
    H = np.linalg.inv(T.T @ T)
    return H @ T.T, T @ H                            # M (3,64), G (64,3)


def feats(X, M, G):
    n = X.shape[0]
    base = (X @ M.T) @ G.T
    r = X - base
    ar = np.abs(r)
    sr = np.sqrt((r * r).mean(1))
    srg = np.maximum(sr, EPS)
    f = np.empty((n, NF))
    f[:, 0] = r.mean(1)
    f[:, 1] = sr
    f[:, 2] = ar.max(1)
    f[:, 3] = r.min(1)
    f[:, 4] = ar.mean(1)
    f[:, 5] = np.sort(ar, 1)[:, -8:].mean(1)
    f[:, 6] = (r ** 3).mean(1) / srg ** 3
    f[:, 7] = (r ** 4).mean(1) / srg ** 4 - 3.0
    S = np.concatenate([np.zeros((n, 1)), np.cumsum(X, 1)], 1)
    ts = np.arange(8, 57)
    dd = (S[:, ts + 8] - S[:, ts]) / 8.0 - (S[:, ts] - S[:, ts - 8]) / 8.0
    add = np.abs(dd)
    f[:, 8] = add.max(1)
    f[:, 9] = ts[add.argmax(1)] / 64.0
    f[:, 10] = add.max(1) / srg
    dx = np.diff(X, 1)
    d2 = np.diff(dx, 1)
    d3 = np.diff(d2, 1)
    f[:, 11] = np.abs(dx).mean(1)
    f[:, 12] = np.abs(dx).max(1)
    f[:, 13] = np.abs(d2).max(1)
    f[:, 14] = np.abs(d3).max(1)
    xc = X - X.mean(1, keepdims=True)
    wj = 2.0 * np.pi * np.arange(D) / D
    ms = np.empty((n, 16)); C = np.empty((n, 16)); Sn = np.empty((n, 16))
    for k in range(1, 17):
        c = xc @ np.cos(k * wj); s = xc @ np.sin(k * wj)
        C[:, k - 1] = c; Sn[:, k - 1] = s
        ms[:, k - 1] = np.sqrt(c * c + s * s)
    k1 = ms.argmax(1)
    f[:, 15] = ms.max(1)
    ms2 = ms.copy(); ms2[np.arange(n), k1] = -1.0
    f[:, 16] = ms2.max(1)
    f[:, 17] = ms.max(1) / (ms2.max(1) + EPS)
    f[:, 18] = k1 / 16.0
    ang = k1[:, None] * wj[None, :]
    ca, sa = np.cos(ang), np.sin(ang)
    m_a = np.sqrt((xc * ca)[:, :32].sum(1) ** 2 + (xc * sa)[:, :32].sum(1) ** 2) / 32.0
    m_b = np.sqrt((xc * ca)[:, 32:].sum(1) ** 2 + (xc * sa)[:, 32:].sum(1) ** 2) / 32.0
    f[:, 19] = m_a; f[:, 20] = m_b
    f[:, 21] = np.log((m_a + 1e-6) / (m_b + 1e-6))
    e0 = (xc ** 2).sum(1)
    c1 = C[np.arange(n), k1]; s1 = Sn[np.arange(n), k1]
    f[:, 22] = (e0 - (c1 * c1 + s1 * s1) / 32.0) / (e0 + EPS)
    f[:, 23] = X.std(1)
    return f


def fit(Z, y):
    n, k = Z.shape
    w = np.zeros(k); b = 0.0
    m = np.zeros(k); v = np.zeros(k); mb = vb = 0.0
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = Z.T @ (p - y) / n + L2 * w
        gb = (p - y).mean()
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == D
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    X = X * (8.0 / 255.0) - 4.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    M, G = design()
    nf = (len(X) * 4) // 5                                   # tuning split: last 20%, file order
    fA = feats(X[:nf], M, G)
    muA = fA.mean(0); sdA = np.maximum(fA.std(0), 1e-9)
    wA, bA = fit((fA - muA) / sdA, y[:nf])
    sc = ((feats(X[nf:], M, G) - muA) / sdA) @ wA + bA
    cand = np.unique(sc)
    mids = np.concatenate([[cand[0] - 1.0], (cand[:-1] + cand[1:]) / 2.0, [cand[-1] + 1.0]])
    yt = y[nf:]
    accs = [((sc > t).astype(np.float64) == yt).mean() for t in mids]
    thr = float(mids[int(np.argmax(accs))])
    f = feats(X, M, G)
    mu = f.mean(0); sd = np.maximum(f.std(0), 1e-9)
    w, b = fit((f - mu) / sd, y)
    out = struct.pack("<4i", MAGIC, d, NF, 0)
    out += M.astype("<f4").tobytes() + G.astype("<f4").tobytes()
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", float(b - thr))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anostat infer: ./infer weights.bin in.rec N  ->  one byte per record, class 0/1.
 * Weights file (see train.py): header 4 x int32, then float32 M[3*d], G[d*3],
 * mu[F], sd[F], w[F], beff.  Class 1 iff sum w_i*(f_i-mu_i)/sd_i + beff > 0. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E5331) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2];
    if (d < 1 || F < 1 || F > 1024 ||
        nw != 16 + 4L * (3L * d + (long)d * 3 + 3L * F + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *M = (const float *)(hd + 4), *G = M + 3L * d;
    const float *mu = G + (long)d * 3, *sd = mu + F, *w = sd + F;
    float beff = w[F];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *xd = malloc(sizeof(double) * d), *r = malloc(sizeof(double) * d);
    double *f = malloc(sizeof(double) * F), *ar = malloc(sizeof(double) * d);
    unsigned char cls[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double mean = 0.0;
        for (int j = 0; j < d; j++) { xd[j] = xi[j] * (8.0 / 255.0) - 4.0; mean += xd[j]; }
        mean /= d;
        double c0 = 0, c1 = 0, c2 = 0;
        for (int j = 0; j < d; j++) {
            c0 += M[j] * xd[j]; c1 += M[d + j] * xd[j]; c2 += M[2 * d + j] * xd[j];
        }
        double e0 = 0.0;
        for (int j = 0; j < d; j++) {
            double base = G[j * 3] * c0 + G[j * 3 + 1] * c1 + G[j * 3 + 2] * c2;
            r[j] = xd[j] - base; ar[j] = fabs(r[j]); e0 += (xd[j] - mean) * (xd[j] - mean);
        }
        double sr = 0, amr = 0, arr = 0, m3 = 0, m4 = 0, mxr = 0, mnr = 1e300;
        for (int j = 0; j < d; j++) {
            sr += r[j] * r[j]; arr += ar[j]; m3 += r[j] * r[j] * r[j]; m4 += r[j] * r[j] * r[j] * r[j];
            if (ar[j] > mxr) mxr = ar[j];
            if (r[j] < mnr) mnr = r[j];
        }
        sr = sqrt(sr / d); amr = arr / d; m3 /= d; m4 /= d;
        double srg = sr > 1e-9 ? sr : 1e-9;
        /* top-8 mean |r| by selection */
        double t8 = 0;
        for (int s = 0; s < 8; s++) {
            int bi = 0;
            for (int j = 1; j < d; j++) if (ar[j] > ar[bi]) bi = j;
            t8 += ar[bi]; ar[bi] = -1.0;
        }
        t8 /= 8.0;
        f[0] = 0; for (int j = 0; j < d; j++) f[0] += r[j]; f[0] /= d;
        f[1] = sr; f[2] = mxr; f[3] = mnr; f[4] = amr; f[5] = t8;
        f[6] = m3 / (srg * srg * srg);
        f[7] = m4 / (srg * srg * srg * srg) - 3.0;
        /* sliding 8-vs-8 mean difference */
        double dsmax = 0; int tbest = 8;
        for (int t = 8; t <= d - 8; t++) {
            double a = 0, b = 0;
            for (int j = t; j < t + 8; j++) a += xd[j];
            for (int j = t - 8; j < t; j++) b += xd[j];
            double dd = fabs(a / 8.0 - b / 8.0);
            if (dd > dsmax) { dsmax = dd; tbest = t; }
        }
        f[8] = dsmax; f[9] = (double)tbest / 64.0; f[10] = dsmax / srg;
        double mdx = 0, mxdx = 0, md2 = 0, md3 = 0;
        for (int j = 0; j + 1 < d; j++) { double v = fabs(xd[j + 1] - xd[j]); mdx += v; if (v > mxdx) mxdx = v; }
        f[11] = mdx / (d - 1); f[12] = mxdx;
        for (int j = 0; j + 2 < d; j++) {
            double v = fabs(xd[j + 2] - 2.0 * xd[j + 1] + xd[j]); if (v > md2) md2 = v;
            if (j + 3 < d) { double u = fabs(xd[j + 3] - 3.0 * xd[j + 2] + 3.0 * xd[j + 1] - xd[j]); if (u > md3) md3 = u; }
        }
        f[13] = md2; f[14] = md3;
        /* Goertzel bins k = 1..16 on mean-removed signal */
        double ms[16], cs[16], sn[16], wj = 2.0 * M_PI / d;
        int k1 = 0; double m1 = -1.0;
        for (int kk = 1; kk <= 16; kk++) {
            double c = 0, s = 0;
            for (int j = 0; j < d; j++) {
                double a = wj * kk * j, v = xd[j] - mean;
                c += v * cos(a); s += v * sin(a);
            }
            cs[kk - 1] = c; sn[kk - 1] = s;
            ms[kk - 1] = sqrt(c * c + s * s);
            if (ms[kk - 1] > m1) { m1 = ms[kk - 1]; k1 = kk; }
        }
        double m2 = -1.0;
        for (int kk = 0; kk < 16; kk++) if (kk != k1 - 1 && ms[kk] > m2) m2 = ms[kk];
        if (m2 < 0) m2 = 0;
        f[15] = m1; f[16] = m2; f[17] = m1 / (m2 + 1e-9); f[18] = (double)k1 / 16.0;
        double ca1 = 0, sa1 = 0, ca2 = 0, sa2 = 0;
        for (int j = 0; j < d; j++) {
            double a = wj * k1 * j, v = xd[j] - mean, vc = v * cos(a), vs = v * sin(a);
            if (j < d / 2) { ca1 += vc; sa1 += vs; } else { ca2 += vc; sa2 += vs; }
        }
        double m_a = sqrt(ca1 * ca1 + sa1 * sa1) / (d / 2.0);
        double m_b = sqrt(ca2 * ca2 + sa2 * sa2) / (d / 2.0);
        f[19] = m_a; f[20] = m_b;
        f[21] = log((m_a + 1e-6) / (m_b + 1e-6));
        f[22] = (e0 - (cs[k1 - 1] * cs[k1 - 1] + sn[k1 - 1] * sn[k1 - 1]) / (d / 2.0)) / (e0 + 1e-9);
        double vx = 0;
        for (int j = 0; j < d; j++) { double q = xd[j] - mean; vx += q * q; }
        f[23] = sqrt(vx / d);
        double sc = beff;
        for (int i = 0; i < F; i++) sc += w[i] * ((f[i] - mu[i]) / sd[i]);
        cls[0] = sc > 0.0 ? 1 : 0;
        put_rec(stdout, cls, 1);
    }
    return 0;
}
```