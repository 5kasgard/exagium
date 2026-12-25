```hypothesis
Family: label-resid — robust residual features + linear classifier. The anomalies are injected corruptions of an otherwise smooth single-frequency noisy sinusoid: a spike, a level shift, or a frequency change. A least-squares fit of one sinusoid (constant + 6 harmonics bank, 64-point window) leaves residuals where a spike/shift/frequency change sticks out; robust statistics of those residuals (top robust z-scores, half-window mean shift, residual-RMS/MAD ratio, raw spike z) are almost linearly separable by construction, unlike raw bytes where a logistic model must learn sinusoid structure from scratch. If a robust-residual logistic model cannot beat the byte-wise label-linear dev accuracy, the injected anomalies are apparently not separable in residual space and the family fails.
```

```python
"""label-resid: robust sinusoid-residual features + logistic head for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, full-batch Adam)
Per window (bytes -> values v = x/255*8 - 4): least-squares fit of constant + cos/sin(2*pi*m*t/64), m=1..6;
residuals r. Features (robust scale s = 1.4826*MAD(r)+1e-3):
 f0 = max|r-med|/s, f1 = 2nd max|r-med|/s, f2 = |mean(r[32:])-mean(r[:32])|/s,
 f3 = rms(r)/s, f4 = max|v-medv|/(1.4826*MAD(v)+1e-3), f5 = f0*f3.
Weights: int32 magic 0x53455246, int32 F, int32 C; float32 mu[F], sd[F], W[C][F], b[C]."""
import json, struct, sys

import numpy as np

SEED, D, F, C = 1, 64, 6, 2
MAGIC, LR, L2, ITERS = 0x53455246, 0.05, 1e-3, 4000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(V):
    t = np.arange(D, dtype=np.float64)
    cols = [np.ones(D)]
    for m in range(1, 7):
        b = 2.0 * np.pi * m * t / D
        cols += [np.cos(b), np.sin(b)]
    A = np.stack(cols, 1)                      # 64 x 13
    coef = V @ np.linalg.pinv(A).T             # n x 13
    R = V - coef @ A.T
    med = np.median(R, 1, keepdims=True)
    ad = np.abs(R - med)
    s = np.sort(ad, 1)
    den = 1.4826 * np.median(ad, 1) + 1e-3
    f0 = s[:, -1] / den
    f1 = s[:, -2] / den
    f2 = np.abs(R[:, 32:].mean(1) - R[:, :32].mean(1)) / den
    f3 = np.sqrt((R * R).mean(1)) / den
    medv = np.median(V, 1, keepdims=True)
    adv = np.abs(V - medv)
    f4 = adv.max(1) / (1.4826 * np.median(adv, 1) + 1e-3)
    f5 = f0 * f3
    return np.stack([f0, f1, f2, f3, f4, f5], 1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    V = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    Fs = feats(V)
    mu, sd = Fs.mean(0), Fs.std(0)
    sd[sd < 1e-9] = 1.0
    Z = ((Fs - mu) / sd).astype(np.float64)
    n = len(Z)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    rng = np.random.default_rng(SEED)
    W = rng.normal(0, 0.01, (F, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, ITERS + 1):
        S = Z @ W + b
        S = S - S.max(1, keepdims=True)
        P = np.exp(S); P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, F, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N
 * Recomputes robust residual features per 64-byte window and applies a linear head.
 * Weights: int32 magic 0x53455246, int32 F, int32 C; float32 mu[F], sd[F], W[C][F], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NC 13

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

static double median(double *a, int n) { /* sorts a in place */
    qsort(a, n, sizeof(double), cmpd);
    return n % 2 ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static int solve(double *M, double *b, int n) { /* row-major n x n, partial pivoting */
    for (int i = 0; i < n; i++) {
        int p = i; double mx = fabs(M[i * n + i]);
        for (int k = i + 1; k < n; k++) { double a = fabs(M[k * n + i]); if (a > mx) { mx = a; p = k; } }
        if (mx < 1e-12) return -1;
        if (p != i) {
            for (int j = i; j < n; j++) { double t = M[i * n + j]; M[i * n + j] = M[p * n + j]; M[p * n + j] = t; }
            double t = b[i]; b[i] = b[p]; b[p] = t;
        }
        for (int k = i + 1; k < n; k++) {
            double fac = M[k * n + i] / M[i * n + i];
            for (int j = i; j < n; j++) M[k * n + j] -= fac * M[i * n + j];
            b[k] -= fac * b[i];
        }
    }
    for (int i = n - 1; i >= 0; i--) {
        double s = b[i];
        for (int j = i + 1; j < n; j++) s -= M[i * n + j] * b[j];
        b[i] = s / M[i * n + i];
    }
    return 0;
}

static void features(const unsigned char *xb, double *f) {
    double v[D], r[D], A[NC], XtX[NC * NC], Xty[NC], coef[NC];
    memset(XtX, 0, sizeof XtX); memset(Xty, 0, sizeof Xty); memset(coef, 0, sizeof coef);
    for (int j = 0; j < D; j++) v[j] = (double)xb[j] / 255.0 * 8.0 - 4.0;
    for (int t = 0; t < D; t++) {
        A[0] = 1.0;
        for (int m = 1; m <= 6; m++) {
            double b = 2.0 * M_PI * m * t / D;
            A[2 * m - 1] = cos(b); A[2 * m] = sin(b);
        }
        for (int i = 0; i < NC; i++) {
            Xty[i] += A[i] * v[t];
            for (int j = 0; j < NC; j++) XtX[i * NC + j] += A[i] * A[j];
        }
    }
    if (solve(XtX, Xty, NC) == 0) for (int i = 0; i < NC; i++) coef[i] = Xty[i];
    for (int t = 0; t < D; t++) {
        A[0] = 1.0;
        for (int m = 1; m <= 6; m++) {
            double b = 2.0 * M_PI * m * t / D;
            A[2 * m - 1] = cos(b); A[2 * m] = sin(b);
        }
        double fit = 0.0;
        for (int i = 0; i < NC; i++) fit += coef[i] * A[i];
        r[t] = v[t] - fit;
    }
    double tmp[D], med, mad, den, mean1 = 0.0, mean2 = 0.0, ms = 0.0, top1 = 0.0, top2 = 0.0;
    memcpy(tmp, r, sizeof r); med = median(tmp, D);
    for (int t = 0; t < D; t++) tmp[t] = fabs(r[t] - med);
    mad = median(tmp, D);
    for (int t = 0; t < D; t++) {
        double a = fabs(r[t] - med);
        if (a > top1) { top2 = top1; top1 = a; } else if (a > top2) top2 = a;
        ms += r[t] * r[t];
        if (t < 32) mean1 += r[t]; else mean2 += r[t];
    }
    den = 1.4826 * mad + 1e-3;
    double rms = sqrt(ms / D);
    f[0] = top1 / den; f[1] = top2 / den;
    f[2] = fabs(mean2 - mean1) / 32.0 / den;
    f[3] = rms / den;
    memcpy(tmp, v, sizeof v); double medv = median(tmp, D);
    double madv = 0.0, sp = 0.0;
    for (int t = 0; t < D; t++) tmp[t] = fabs(v[t] - medv);
    madv = median(tmp, D);
    for (int t = 0; t < D; t++) { double a = fabs(v[t] - medv); if (a > sp) sp = a; }
    f[4] = sp / (1.4826 * madv + 1e-3);
    f[5] = f[0] * f[3];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x46 || wb[1] != 0x52 || wb[2] != 0x45 || wb[3] != 0x53) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t C = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    if (F < 1 || F > 1024 || C < 1 || C > 256 || nw != 12 + 4L * (2 * F + (long)C * F + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * F);
    double *sc = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++) {
                double sdj = sd[j] > 0.0f ? sd[j] : 1.0f;
                s += (double)W[(long)c * F + j] * (f[j] - mu[j]) / sdj;
            }
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```