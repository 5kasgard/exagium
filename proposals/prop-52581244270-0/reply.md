```hypothesis
Family: label-anofeat-logit — a fixed 43-dimensional anomaly-feature vector (level/first/second-difference spike statistics, half-window mean shift, 5-point moving-average residual peak and spread, and 33 log DFT magnitude bins) fed to a multinomial logistic regression trained with Adam in numpy.
Why: injected anomalies in these 64-sample windows are rare, additive, and structurally typed — an impulse spike shows up as a huge second difference, a level shift as a half-window mean gap, a frequency change as shifted DFT energy — so a handful of physically-motivated features should separate classes far better than 64 per-byte z-scored tables (label-linear), while inference stays one double-precision pass per window.
Cost: ~43 features + a 33x64 DFT from precomputed tables ≈ a few thousand instructions per item, near the cheap end of the front (7860 for spec).
Falsified if: dev accuracy ≤ 0.905 (majority floor) or ≤ label-linear's, which would mean the quantized sinusoids carry information these features miss.
```

```python
"""label-anofeat-logit: 43 hand-crafted anomaly features + multinomial logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per 64-byte window (decoded x = raw*8/255 - 4):
  mean, std, max|d1|, std d1, max|d2|, mean|d2|, std d2, |mean(half2)-mean(half1)|,
  max|resid| and std of resid vs 5-point moving average (interior), log1p|rfft| (33 bins).
Weights: int32 magic 0x41464331, nf, C; float32 mu[nf], sd[nf], W[nf][C], b[C]."""
import json, struct, sys

import numpy as np

SEED, ITERS, LR, L2 = 1, 3000, 0.05, 1e-4


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    F = []
    F.append(X.mean(1))
    F.append(X.std(1))
    d1 = np.diff(X, axis=1)
    d2 = np.diff(X, 2, axis=1)
    F.append(np.abs(d1).max(1))
    F.append(d1.std(1))
    F.append(np.abs(d2).max(1))
    F.append(np.abs(d2).mean(1))
    F.append(d2.std(1))
    F.append(np.abs(X[:, 32:].mean(1) - X[:, :32].mean(1)))
    cs = np.concatenate([np.zeros((X.shape[0], 1)), np.cumsum(X, axis=1)], axis=1)
    ma = (cs[:, 5:] - cs[:, :-5]) / 5.0          # ma[:, j] = mean(X[j..j+4]), j = 0..59
    resid = X[:, 2:62] - ma                       # residual at interior centers t = 2..61
    F.append(np.abs(resid).max(1))
    F.append(resid.std(1))
    S = np.abs(np.fft.rfft(X, axis=1))            # (n, 33)
    F.append(np.log1p(S))
    return np.concatenate([f[:, None] if f.ndim == 1 else f for f in F], axis=1)


def main():
    json.load(open(sys.argv[1]))
    d = 64
    Xr = records(sys.argv[2])
    X = np.frombuffer(b"".join(Xr), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    X = X * 8.0 / 255.0 - 4.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    Ftr = features(X)
    nf = Ftr.shape[1]
    mu = Ftr.mean(0)
    sd = Ftr.std(0)
    sd[sd == 0] = 1.0
    Z = ((Ftr - mu) / sd).astype(np.float64)
    n = Z.shape[0]
    Y = np.eye(C)[y]
    W = np.zeros((nf, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros(C); vb = np.zeros(C)
    b1p, b2p, eps = 0.9, 0.999, 1e-8
    for t in range(1, ITERS + 1):
        S = Z @ W + b
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = b1p * mW + (1 - b1p) * gW; vW = b2p * vW + (1 - b2p) * gW * gW
        mb = b1p * mb + (1 - b1p) * gb; vb = b2p * vb + (1 - b2p) * gb * gb
        W -= LR * (mW / (1 - b1p ** t)) / (np.sqrt(vW / (1 - b2p ** t)) + eps)
        b -= LR * (mb / (1 - b1p ** t)) / (np.sqrt(vb / (1 - b2p ** t)) + eps)
    out = struct.pack("<3i", 0x41464331, nf, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat-logit inference: ./infer weights.bin in.rec N
 * Recomputes the 43 features (see train.py) per 64-byte window in double, z-scores with
 * stored mu/sd, and outputs the argmax class byte (first max wins).
 * Weights: int32 magic 0x41464331, nf, C; float32 mu[nf], sd[nf], W[nf][C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 43
#define MAGIC 0x41464331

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

static double ct[NF_DFT][D], st[NF_DFT][D]; /* placeholder, replaced below */
#define NF_DFT_UNUSED

static double CT[33][D], ST[33][D];

static void mean_std(const double *v, int n, double *mu, double *sd) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += v[i];
    double m = s / n;
    double q = 0.0;
    for (int i = 0; i < n; i++) { double e = v[i] - m; q += e * e; }
    *mu = m; *sd = sqrt(q / n);
}

static void features(const unsigned char *rec, double *F, const float *mu, const float *sd) {
    double v[D], d1[D - 1], d2[D - 2], m, s;
    for (int i = 0; i < D; i++) v[i] = (double)rec[i] * 8.0 / 255.0 - 4.0;
    for (int i = 0; i < D - 1; i++) d1[i] = v[i + 1] - v[i];
    for (int i = 0; i < D - 2; i++) d2[i] = v[i + 2] - 2.0 * v[i + 1] + v[i];
    mean_std(v, D, &m, &s);
    F[0] = m; F[1] = s;
    double mx = 0.0; for (int i = 0; i < D - 1; i++) if (fabs(d1[i]) > mx) mx = fabs(d1[i]);
    F[2] = mx; mean_std(d1, D - 1, &m, &s); F[3] = s;
    mx = 0.0; for (int i = 0; i < D - 2; i++) if (fabs(d2[i]) > mx) mx = fabs(d2[i]);
    F[4] = mx;
    double a = 0.0; for (int i = 0; i < D - 2; i++) a += fabs(d2[i]);
    F[5] = a / (D - 2); mean_std(d2, D - 2, &m, &s); F[6] = s;
    double h1 = 0.0, h2 = 0.0;
    for (int i = 0; i < D / 2; i++) { h1 += v[i]; h2 += v[i + D / 2]; }
    F[7] = fabs(h2 / (D / 2) - h1 / (D / 2));
    double rmax = 0.0, rsq = 0.0; int rn = D - 4;
    for (int t = 2; t <= D - 3; t++) {
        double ma = (v[t - 2] + v[t - 1] + v[t] + v[t + 1] + v[t + 2]) / 5.0;
        double r = v[t] - ma;
        if (fabs(r) > rmax) rmax = fabs(r);
        rsq += r * r;
    }
    F[8] = rmax; F[9] = sqrt(rsq / rn);
    for (int k = 0; k < 33; k++) {
        double re = 0.0, im = 0.0;
        for (int t = 0; t < D; t++) {
            re += v[t] * CT[k][t];
            im -= v[t] * ST[k][t];
        }
        F[10 + k] = log1p(sqrt(re * re + im * im));
    }
    for (int i = 0; i < NF; i++) {
        double z = (F[i] - (double)mu[i]) / ((double)sd[i] != 0.0 ? (double)sd[i] : 1.0);
        F[i] = z;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    for (int k = 0; k < 33; k++)
        for (int t = 0; t < D; t++) {
            double ang = 2.0 * M_PI * (double)k * (double)t / (double)D;
            CT[k][t] = cos(ang); ST[k][t] = sin(ang);
        }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf, C;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (magic != MAGIC || nf != NF || C != 2 ||
        nw != 12L + 4L * ((long)nf * 2 + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12);
    const float *sd = mu + nf;
    const float *W = sd + nf;
    const float *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF];
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, F, mu, sd);
        double s0 = (double)b[0], s1 = (double)b[1];
        for (int j = 0; j < NF; j++) {
            s0 += F[j] * (double)W[(long)j * C];
            s1 += F[j] * (double)W[(long)j * C + 1];
        }
        best = s1 > s0 ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```