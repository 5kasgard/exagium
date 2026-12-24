```hypothesis
Family: label-anofeat — hand-crafted time-domain/spectral features (mean, std, max deviation, max first/second difference, half-window mean shift, DFT magnitudes at 10 frequencies over the full window and each half, sign-change count) feeding a class-weighted logistic regression trained in numpy.
Why: the anomalies are generative and localized — spikes dominate second differences, level shifts dominate the half-mean difference, frequency changes move DFT energy between window halves. Per-byte positional tables (label-linear) must learn these dynamics from scratch with ~4000 examples; 37 engineered features make them near-linearly separable, so accuracy should rise sharply at tiny per-item cost (~2k flops in C).
Training: standardize, Adam full-batch with positive-class weighting, and the decision threshold is tuned on the card's tuning split (last 20% of train.in) then baked into the bias, so infer.c stays a plain argmax.
Falsification: if dev accuracy of anofeat does not exceed label-linear's (or match it at clearly lower ns/item), the engineered features are not capturing the injected anomaly types and the family should be dropped.
```

```python
"""label-anofeat: engineered time-domain/spectral features + class-weighted logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, single thread)
Features (on v = byte*8/255 - 4): mean, std, max|v-mean|, max|dv|, max|d2v|, mean(v[32:])-mean(v[:32]),
|DFT| at k in {1,2,3,4,5,6,8,10,12,16} over the full window and over each half, sign-change count.
Format: int32 magic 0x414E4F31, F, C=2, D; float32 mu[F], sd[F], w[F], b0, b1 (threshold folded into b1)."""
import math
import os
import struct
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np

KF = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16)
NF = 37
STEPS, LR, L2 = 2000, 0.1, 1e-3
MAGIC = 0x414E4F31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    D = X.shape[1]
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    m = V.mean(1)
    sd = V.std(1)
    mad = np.abs(V - m[:, None]).max(1)
    d1 = np.abs(np.diff(V, axis=1)).max(1)
    d2 = np.abs(V[:, 2:] - 2.0 * V[:, 1:-1] + V[:, :-2]).max(1)
    h = D // 2
    md = V[:, h:].mean(1) - V[:, :h].mean(1)
    E = np.exp(-2j * np.pi * np.outer(np.array(KF), np.arange(D)) / D)
    Ff = np.abs(V @ E.T)
    E2 = np.exp(-2j * np.pi * np.outer(np.array(KF), np.arange(h)) / h)
    F1 = np.abs(V[:, :h] @ E2.T)
    F2 = np.abs(V[:, h:] @ E2.T)
    s = V > m[:, None]
    scz = (s[:, 1:] != s[:, :-1]).sum(1).astype(np.float64)
    return np.column_stack([m, sd, mad, d1, d2, md, Ff, F1, F2, scz])


def fit(Ftr, y):
    mu = Ftr.mean(0)
    s = Ftr.std(0)
    s[s == 0] = 1.0
    Z = (Ftr - mu) / s
    wpos = (y == 0).sum() / max((y == 1).sum(), 1)
    sw = np.where(y == 1, wpos, 1.0)
    sw = sw / sw.sum()
    w = np.zeros(Z.shape[1])
    b = 0.0
    mw = np.zeros_like(w)
    vw = np.zeros_like(w)
    mb = vb = 0.0
    for t in range(1, STEPS + 1):
        z = np.clip(Z @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        gz = sw * (p - y)
        gw = Z.T @ gz + L2 * w
        gb = gz.sum()
        mw = 0.9 * mw + 0.1 * gw
        vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        c = LR / (1 - 0.9 ** t)
        w -= c * (mw / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8))
        b -= c * (mb / (math.sqrt(vb / (1 - 0.999 ** t)) + 1e-8))
    return mu, s, w, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(X)
    n = len(y)
    cut = 4 * n // 5
    mu, s, w, b = fit(F[:cut], y[:cut])
    zv = (F[cut:] - mu) / s @ w + b
    pv = 1.0 / (1.0 + np.exp(-np.clip(zv, -30, 30)))
    best_t, best_a = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        a = ((pv >= t).astype(np.int64) == y[cut:]).mean()
        if a > best_a:
            best_a, best_t = a, float(t)
    tau = math.log(best_t / (1.0 - best_t))
    mu, s, w, b = fit(F, y)
    wf = (w / s).astype(np.float32)
    b1 = np.float32(b - tau - float(np.sum(w * mu / s)))
    out = struct.pack("<4i", MAGIC, NF, card["classes"], X.shape[1])
    out += mu.astype("<f4").tobytes() + s.astype("<f4").tobytes() + wf.astype("<f4").tobytes()
    out += struct.pack("<ff", 0.0, b1)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the engineered features of train.py in double precision and applies a linear
 * classifier with the tuned decision threshold folded into b1 (class 1 iff s1 > s0 = 0).
 * Format: int32 magic 0x414E4F31, F, C=2, D; float32 mu[F], sd[F], w[F], b0, b1. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MAGIC 0x414E4F31
#define NF 37

static const int KF[10] = {1, 2, 3, 4, 5, 6, 8, 10, 12, 16};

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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2], D = hd[3];
    if (F != NF || C != 2 || D < 8 || D > 4096 || nw != 16 + 4L * (3L * F + 2)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F, *wf = sd + F;
    const float *b0 = wf + F, *b1 = b0 + 1;
    (void)b0; /* s0 is exactly 0 */
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    static double v[4096];
    double fe[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double m = 0.0;
        for (int j = 0; j < D; j++) { v[j] = xi[j] * (8.0 / 255.0) - 4.0; m += v[j]; }
        m /= D;
        double var = 0.0, mad = 0.0, d1 = 0.0, d2 = 0.0;
        for (int j = 0; j < D; j++) {
            double dv = v[j] - m; var += dv * dv;
            double a = fabs(dv); if (a > mad) mad = a;
        }
        var /= D;
        double s = sqrt(var);
        for (int j = 0; j + 1 < D; j++) { double a = fabs(v[j + 1] - v[j]); if (a > d1) d1 = a; }
        for (int j = 0; j + 2 < D; j++) { double a = fabs(v[j + 2] - 2.0 * v[j + 1] + v[j]); if (a > d2) d2 = a; }
        int h = D / 2;
        double m1 = 0.0, m2 = 0.0;
        for (int j = 0; j < h; j++) m1 += v[j];
        for (int j = h; j < D; j++) m2 += v[j];
        m1 /= h; m2 /= D - h;
        int o = 6;
        for (int kk = 0; kk < 10; kk++) {
            double re = 0.0, im = 0.0;
            for (int j = 0; j < D; j++) {
                double a = -2.0 * M_PI * KF[kk] * j / D;
                re += v[j] * cos(a); im += v[j] * sin(a);
            }
            fe[o++] = sqrt(re * re + im * im);
        }
        for (int half = 0; half < 2; half++) {
            const double *vh = v + half * h;
            for (int kk = 0; kk < 10; kk++) {
                double re = 0.0, im = 0.0;
                for (int j = 0; j < h; j++) {
                    double a = -2.0 * M_PI * KF[kk] * j / h;
                    re += vh[j] * cos(a); im += vh[j] * sin(a);
                }
                fe[o++] = sqrt(re * re + im * im);
            }
        }
        int sc = 0, prev = v[0] > m;
        for (int j = 1; j < D; j++) { int cur = v[j] > m; if (cur != prev) sc++; prev = cur; }
        fe[0] = m; fe[1] = s; fe[2] = mad; fe[3] = d1; fe[4] = d2; fe[5] = m2 - m1; fe[36] = (double)sc;
        double s1 = (double)*b1;
        for (int j = 0; j < F; j++) {
            if (sd[j] != 0.0f) s1 += (double)wf[j] * (fe[j] - (double)mu[j]) / (double)sd[j];
        }
        unsigned char out = (s1 > 0.0) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```