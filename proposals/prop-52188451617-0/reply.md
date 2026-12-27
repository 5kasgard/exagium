```hypothesis
Family: label-residfeat — a handcrafted residual-feature linear model. Each 64-sample window is detrended (fit line removed), then 8 scalar features are computed: max |residual|/robust-sigma, mean of top-3 residuals (spike detector), best-split mean shift (level shift), full-spectrum DFT peakiness, half-vs-half spectrum mismatch (frequency change), residual kurtosis, max step difference, mean |residual|. A logistic regression over these standardized features is trained in numpy and exported as float32 weights; infer.c recomputes the same features in double and applies the linear scores.
Why it should win: the three anomaly types (spike, level shift, frequency change) map almost one-to-one onto features 0-1, 2, and 4, while normal noisy sinusoids keep all of them near their Gaussian baselines; 8 informative features from 4000 examples is a very easy fit, far better than learning byte tables from raw pixels as label-linear does. Cost per item is a few thousand flops, cheaper than the 64x256 table lookups of label-linear.
Failure mode: if the generator's anomalies are subtler than assumed (e.g. small, gradual, or matched to the sinusoid), features saturate near normal values and accuracy collapses toward majority — dev accuracy at or below label-linear would show this family does not work.
```

```python
"""Residual-feature linear family for anomaly windows (label tasks with 64-byte ordinal items).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Each window is converted to signal v = byte*8/255 - 4 and linearly detrended; robust sigma = 1.4826*MAD of
residuals. 8 features: max|resid|/sigma, top-3 mean/sigma, best-split mean shift, DFT peakiness (k=1..16),
half-vs-half spectrum mismatch (k=1..8), residual kurtosis, max |diff|/sigma, mean|resid|/sigma. Logistic
regression on standardized features, full-batch Adam lr 5e-2, L2 1e-4, 4000 steps.
Weights: int32 magic 0x31534552 ("RES1"), F, C, 0; then float32 mu[F], sd[F], W[F*C], b[C]."""
import json, struct, sys

import numpy as np

SEED, STEPS, LR, L2 = 1, 4000, 0.05, 1e-4
MAGIC = 0x31534552


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = V.shape
    t = np.arange(d) - (d - 1) / 2.0
    slope = (V * t).sum(1) / (t * t).sum()
    a = V.mean(1)
    R = V - a[:, None] - slope[:, None] * t
    absr = np.abs(R)
    srt = np.sort(absr, axis=1)
    med = (srt[:, (d - 1) // 2] + srt[:, d // 2]) / 2.0
    sig = np.maximum(1.4826 * med, 1e-6)
    fs = [absr.max(1) / sig]
    fs.append(srt[:, -3:].sum(1) / (3 * sig))
    P = np.concatenate([np.zeros((n, 1)), np.cumsum(R, axis=1)], axis=1)
    tot = P[:, d]
    ss = np.arange(1, d)
    mL = P[:, ss] / ss
    mR = (tot[:, None] - P[:, ss]) / (d - ss)
    fs.append((np.abs(mL - mR) * np.sqrt(ss * (d - ss) / float(d))).max(1) / sig)
    K = 16
    ang = -2j * np.pi * np.outer(np.arange(1, K + 1), np.arange(d)) / d
    Xk = np.abs(R @ np.exp(ang).T)
    fs.append(Xk.max(1) / (Xk.mean(1) + 1e-9))
    K2, d2 = 8, d // 2
    ang2 = -2j * np.pi * np.outer(np.arange(1, K2 + 1), np.arange(d2)) / d2
    E2 = np.exp(ang2)
    X1 = np.abs(R[:, :d2] @ E2.T)
    X2 = np.abs(R[:, d2:] @ E2.T)
    fs.append(np.abs(X1 - X2).max(1) / ((X1 + X2).mean() + 1e-9))
    fs.append((R ** 4).mean(1) / sig ** 4)
    fs.append(np.abs(np.diff(V, axis=1)).max(1) / sig)
    fs.append(absr.mean(1) / sig)
    return np.stack(fs, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    mu = F.mean(0)
    sd = np.maximum(F.std(0), 1e-9)
    Z = (F - mu) / sd
    n, k = Z.shape
    W = np.zeros((k, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.eye(C)[y]
    for t in range(1, STEPS + 1):
        S = Z @ W + b
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, k, C, 0)
    out += (mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
            + W.astype("<f4").tobytes() + b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Residual-feature linear family for anomaly windows: ./infer weights.bin in.rec N
 * Input records are 64-byte windows; output is one byte, the argmax class (first max wins).
 * Weights format (see train.py): int32 magic 0x31534552, F, C, 0; float32 mu[F], sd[F], W[F*C], b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

/* 8 features, matching train.py features() in float64. */
static void feat(const unsigned char *x, double *f) {
    double V[64], R[64], srt[64], P[65];
    double sum = 0.0;
    for (int i = 0; i < 64; i++) { V[i] = x[i] * (8.0 / 255.0) - 4.0; sum += V[i]; }
    double a = sum / 64.0;
    double tv = 0.0, tc = 0.0;
    for (int i = 0; i < 64; i++) { double t = i - 31.5; tv += V[i] * t; tc += t * t; }
    double slope = tv / tc;
    double maxa = 0.0, suma = 0.0, maxd = 0.0, m4 = 0.0;
    for (int i = 0; i < 64; i++) {
        R[i] = V[i] - a - slope * (i - 31.5);
        srt[i] = fabs(R[i]);
        if (srt[i] > maxa) maxa = srt[i];
        suma += srt[i];
        m4 += R[i] * R[i] * R[i] * R[i];
        if (i) { double dd = fabs(V[i] - V[i - 1]); if (dd > maxd) maxd = dd; }
    }
    qsort(srt, 64, sizeof(double), cmpd);
    double med = (srt[31] + srt[32]) / 2.0;
    double sig = 1.4826 * med; if (sig < 1e-6) sig = 1e-6;
    f[0] = maxa / sig;
    f[1] = (srt[63] + srt[62] + srt[61]) / (3 * sig);
    P[0] = 0.0;
    for (int i = 0; i < 64; i++) P[i + 1] = P[i] + R[i];
    double tot = P[64], best = 0.0;
    for (int s = 1; s < 64; s++) {
        double mL = P[s] / s, mR = (tot - P[s]) / (64 - s);
        double sc = fabs(mL - mR) * sqrt(s * (64.0 - s) / 64.0);
        if (sc > best) best = sc;
    }
    f[2] = best / sig;
    double kmax = 0.0, ksum = 0.0;
    for (int k = 1; k <= 16; k++) {
        double re = 0.0, im = 0.0;
        for (int i = 0; i < 64; i++) {
            double ph = -2.0 * M_PI * k * i / 64.0;
            re += R[i] * cos(ph); im += R[i] * sin(ph);
        }
        double m = sqrt(re * re + im * im);
        ksum += m; if (m > kmax) kmax = m;
    }
    f[3] = kmax / (ksum / 16.0 + 1e-9);
    double f4max = 0.0, den = 0.0;
    for (int k = 1; k <= 8; k++) {
        double r1 = 0.0, i1 = 0.0, r2 = 0.0, i2 = 0.0;
        for (int i = 0; i < 32; i++) {
            double ph = -2.0 * M_PI * k * i / 32.0;
            r1 += R[i] * cos(ph); i1 += R[i] * sin(ph);
            r2 += R[i + 32] * cos(ph); i2 += R[i + 32] * sin(ph);
        }
        double m1 = sqrt(r1 * r1 + i1 * i1), m2 = sqrt(r2 * r2 + i2 * i2);
        den += m1 + m2;
        double dd = fabs(m1 - m2); if (dd > f4max) f4max = dd;
    }
    f[4] = f4max / (den / 16.0 + 1e-9);
    f[5] = m4 / 64.0 / (sig * sig * sig * sig);
    f[6] = maxd / sig;
    f[7] = suma / 64.0 / sig;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = (int32_t)wb[0] | wb[1] << 8 | wb[2] << 16 | (int32_t)wb[3] << 24;
    int32_t F = (int32_t)wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t C = (int32_t)wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    if (magic != 0x31534552 || F != 8 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    double mu[8], sd[8], W[8 * 256], b[256];
    long off = 16;
    for (int i = 0; i < F; i++) { float v; memcpy(&v, wb + off + 4L * i, 4); mu[i] = v; }
    off += 4L * F;
    for (int i = 0; i < F; i++) { float v; memcpy(&v, wb + off + 4L * i, 4); sd[i] = v; }
    off += 4L * F;
    for (long i = 0; i < (long)F * C; i++) { float v; memcpy(&v, wb + off + 4L * i, 4); W[i] = v; }
    off += 4L * F * C;
    for (int i = 0; i < C; i++) { float v; memcpy(&v, wb + off + 4L * i, 4); b[i] = v; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[8];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        feat(xi, f);
        double s[256];
        for (int c = 0; c < C; c++) {
            double t = b[c];
            for (int j = 0; j < F; j++) t += W[(long)j * C + c] * ((f[j] - mu[j]) / sd[j]);
            s[c] = t;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```