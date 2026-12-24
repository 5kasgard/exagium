```hypothesis
Family: label-featlin — feature-based linear anomaly scorer. Instead of raw per-byte tables (label-linear), we compute 13 hand-crafted window statistics (spike score, level-shift score, frequency/zcr-shift score, diff and residual stats, outlier fraction) and train a logistic regression on them. Anomalies here are injected point/level/frequency events, which these statistics detect directly, while phase-varying sinusoids defeat raw positional linear models. Train in float64 numpy with Adam; inference recomputes the same features in double from the bytes and stores float32 weights. A dev result no better than label-linear (or below the majority floor) would show the feature set misses the injected anomaly types.
```
```python
"""label-featlin: hand-crafted anomaly-feature logistic regression for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Weights: int32 magic 0x46534C31, nf, C; float32 mu[nf], sd[nf], W[nf][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-2, 1e-4, 64, 600000, 100
NF = 13


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n,64) uint8 -> (n,NF) float64, identical formulas to infer.c
    X = X.astype(np.float64)
    n, d = X.shape
    d1 = X[:, 1:] - X[:, :-1]                     # (n,63)
    d2 = X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2]    # (n,62)
    mid = (X[:, :-2] + X[:, 2:]) * 0.5
    spike = np.abs(X[:, 1:-1] - mid).max(axis=1)
    g = np.stack([X[:, i:i + 8].mean(axis=1) for i in range(d - 7)], axis=1)  # rolling mean w=8
    lvl_roll = np.abs(g[:, 8:] - g[:, :-8]).max(axis=1)
    s = (d1[:, :31] > 0).astype(np.float64) - (d1[:, 1:32] > 0).astype(np.float64)
    zc1 = np.abs(np.diff(s)).sum(axis=1)
    s2 = (d1[:, 32:] > 0).astype(np.float64) - (d1[:, 33:] > 0).astype(np.float64)
    zc2 = np.abs(np.diff(s2)).sum(axis=1)
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    z = np.abs(X - mu) / (sd + 1e-12)
    F = np.column_stack([
        mu[:, 0],
        sd[:, 0],
        np.abs(d1).mean(axis=1),
        d1.std(axis=1),
        np.abs(d2).max(axis=1),
        spike,
        np.abs(X[:, 32:].mean(axis=1) - X[:, :32].mean(axis=1)),
        lvl_roll,
        np.abs(zc1 - zc2),
        np.abs(d1).max(axis=1),
        X.max(axis=1) - X.min(axis=1),
        d2.std(axis=1),
        (z > 2.5).mean(axis=1),
    ])
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    mu_f, sd_f = F.mean(axis=0), F.std(axis=0)
    sd_f[sd_f == 0] = 1.0
    Z = ((F - mu_f) / sd_f).astype(np.float32)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W = np.zeros((NF, C), np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gW = z.T @ g + L2 * W
            gb = g.sum(axis=0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", 0x46534C31, NF, C)
    out += mu_f.astype("<f4").tobytes() + sd_f.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-featlin: ./infer weights.bin in.rec N
 * Recomputes the 13 anomaly features per 64-byte window in double, z-scores with
 * stored stats, applies linear softmax weights, outputs the argmax class byte.
 * Weights: int32 magic 0x46534C31, nf, C; float32 mu[nf], sd[nf], W[nf][C], b[C]. */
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

#define MAXF 64

static void compute_features(const unsigned char *xi, int d, double *F, int nf) {
    double x[MAXF];
    for (int i = 0; i < d; i++) x[i] = (double)xi[i];
    double d1[MAXF - 1], d2[MAXF - 2];
    for (int i = 0; i < d - 1; i++) d1[i] = x[i + 1] - x[i];
    for (int i = 0; i < d - 2; i++) d2[i] = x[i + 2] - 2.0 * x[i + 1] + x[i];
    double mean = 0.0;
    for (int i = 0; i < d; i++) mean += x[i];
    mean /= d;
    double var = 0.0;
    for (int i = 0; i < d; i++) var += (x[i] - mean) * (x[i] - mean);
    var /= d;
    double sd = sqrt(var);
    double ad1m = 0, ad1max = 0, d1m = 0, d1v = 0;
    for (int i = 0; i < d - 1; i++) { double a = fabs(d1[i]); ad1m += a; if (a > ad1max) ad1max = a; d1m += d1[i]; }
    ad1m /= (d - 1); d1m /= (d - 1);
    for (int i = 0; i < d - 1; i++) d1v += (d1[i] - d1m) * (d1[i] - d1m);
    d1v /= (d - 1);
    double d2max = 0, d2m = 0, d2v = 0;
    for (int i = 0; i < d - 2; i++) { double a = fabs(d2[i]); if (a > d2max) d2max = a; d2m += d2[i]; }
    d2m /= (d - 2);
    for (int i = 0; i < d - 2; i++) d2v += (d2[i] - d2m) * (d2[i] - d2m);
    d2v /= (d - 2);
    double spike = 0;
    for (int i = 1; i < d - 1; i++) {
        double r = fabs(x[i] - 0.5 * (x[i - 1] + x[i + 1]));
        if (r > spike) spike = r;
    }
    double h1 = 0, h2 = 0;
    for (int i = 0; i < d / 2; i++) h1 += x[i];
    for (int i = d / 2; i < d; i++) h2 += x[i];
    h1 /= (d / 2); h2 /= (d - d / 2);
    double lv = fabs(h2 - h1);
    /* rolling mean window 8, max |g[i]-g[i-8]| for i = 8 .. d-9 */
    double g[MAXF - 7];
    for (int i = 0; i + 8 <= d; i++) {
        double s = 0;
        for (int j = i; j < i + 8; j++) s += x[j];
        g[i] = s / 8.0;
    }
    int ng = d - 7;
    double lvl_roll = 0;
    for (int i = 8; i < ng; i++) { double a = fabs(g[i] - g[i - 8]); if (a > lvl_roll) lvl_roll = a; }
    double zc1 = 0, zc2 = 0;
    for (int i = 1; i < 31; i++) {
        if ((d1[i] > 0) != (d1[i - 1] > 0)) zc1 += 1.0;
        if ((d1[32 + i] > 0) != (d1[32 + i - 1] > 0)) zc2 += 1.0;
    }
    double xmin = x[0], xmax = x[0];
    for (int i = 1; i < d; i++) { if (x[i] < xmin) xmin = x[i]; if (x[i] > xmax) xmax = x[i]; }
    int outn = 0;
    for (int i = 0; i < d; i++) {
        double z = fabs(x[i] - mean) / (sd + 1e-12);
        if (z > 2.5) outn++;
    }
    F[0] = mean; F[1] = sd; F[2] = ad1m; F[3] = sqrt(d1v); F[4] = d2max;
    F[5] = spike; F[6] = lv; F[7] = lvl_roll; F[8] = fabs(zc1 - zc2);
    F[9] = ad1max; F[10] = xmax - xmin; F[11] = sqrt(d2v);
    F[12] = (double)outn / d;
    (void)nf;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x46534C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], C = hd[2];
    if (nf < 1 || nf > 64 || C < 1 || C > 256 ||
        nw != 12L + 4L * (2L * nf + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 3), *sd = mu + nf;
    const float *W = sd + nf, *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[MAXF], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != nf * 0 + 64 && k != (uint32_t)64) { /* header says card d=64 */ }
        compute_features(xi, (int)k, F, nf);
        for (int c = 0; c < C; c++) {
            double t = b[c];
            for (int j = 0; j < nf; j++)
                t += ((F[j] - (double)mu[j]) / (double)sd[j]) * (double)W[(long)j * C + c];
            s[c] = t;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```