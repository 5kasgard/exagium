```hypothesis
Family: label-anofeat — a feature-based classifier for anomaly windows. Instead of raw bytes,
train.py computes 21 fixed features per 64-sample window (level stats, jump/spike statistics on
first/second differences, and 8 DFT band magnitudes plus spectral-concentration ratio), z-scores
them on train, and fits a multinomial logistic model with Adam (numpy only, seed fixed).
Why: the injected anomalies are spike (+-8 sd), level shift (+6 sd) and frequency change; spikes
and shifts are visible in jump/level features, frequency change only in the spectrum — a per-byte
linear table (label-linear) cannot represent either cheaply, so feature logistic should beat it on
dev accuracy at a similar or lower per-item cost (21 features + DFT vs 64-byte table dot product).
Falsification: if dev accuracy of label-anofeat is <= label-linear's, or reproduce fails, the
family is not useful and the handcrafted features miss the anomaly structure.
```
```python
"""label-anofeat: handcrafted anomaly features + multinomial logistic regression (numpy only).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1)
Features per 64-byte window (bytes -> float x = b*8/255 - 4):
  0 mean, 1 std, 2 min, 3 max|x|, 4 count |x|>3, 5 range,
  6 mean diff, 7 std diff, 8 max |diff|, 9 max |2nd diff|, 10 count |diff|>2,
  11..18 DFT magnitude |sum_t x_t e^{-i2pi k t/64}|/32 for k=1..8,
  19 max of 11..18, 20 maxmag / (sum mags + eps).
Weights file: magic "AFM1", int32 nfeat, int32 C; float32 mu[nf], sd[nf], W[nf][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-2, 1e-4, 64, 600000, 200
NF = 21


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X float64, shape (n, 64): byte values already mapped to x = b*8/255 - 4
    n = X.shape[0]
    dx = np.diff(X, axis=1)
    d2 = np.diff(X, 2, axis=1)
    F = np.empty((n, NF), dtype=np.float64)
    F[:, 0] = X.mean(1)
    F[:, 1] = X.std(1)
    F[:, 2] = X.min(1)
    F[:, 3] = np.abs(X).max(1)
    F[:, 4] = (np.abs(X) > 3.0).sum(1)
    F[:, 5] = X.max(1) - X.min(1)
    F[:, 6] = dx.mean(1)
    F[:, 7] = dx.std(1)
    F[:, 8] = np.abs(dx).max(1)
    F[:, 9] = np.abs(d2).max(1)
    F[:, 10] = (np.abs(dx) > 2.0).sum(1)
    t = np.arange(64, dtype=np.float64)
    mags = np.empty((n, 8), dtype=np.float64)
    for k in range(1, 9):
        ang = 2.0 * np.pi * k * t / 64.0
        re = X @ np.cos(ang)
        im = X @ np.sin(ang)
        mags[:, k - 1] = np.hypot(re, im) / 32.0
    F[:, 11:19] = mags
    F[:, 19] = mags.max(1)
    F[:, 20] = mags.max(1) / (mags.sum(1) + 1e-9)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    raw = records(sys.argv[2])
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(raw), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    X = X * 8.0 / 255.0 - 4.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    nf = F.shape[1]
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-8] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W = np.zeros((nf, C), np.float32)
    b = np.zeros(C, np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gW = z.T @ g + L2 * W
            gb = g.sum(0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = (struct.pack("<4sii", b"AFM1", nf, C)
           + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
           + W.astype("<f4").tobytes() + b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Features per 64-byte window must match train.py exactly (x = b*8/255 - 4).
 * Weights: magic "AFM1", int32 nf, C; float32 mu[nf], sd[nf], W[nf][C], b[C]; one output byte. */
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

#define NF 21

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "AFM1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf, C;
    memcpy(&nf, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (nf != NF || C < 1 || C > 256) { fprintf(stderr, "bad weights header\n"); return 3; }
    if (nw != 16L + 4L * (2L * nf + (long)nf * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16), *sd = mu + nf;
    const float *W = sd + nf, *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF];
    unsigned char best;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        double X[64], dx[63], d2[62];
        double s = 0, s2 = 0, mn = 1e9, mx = -1e9, mxa = 0, c4 = 0;
        for (int t = 0; t < 64; t++) {
            X[t] = xi[t] * 8.0 / 255.0 - 4.0;
            s += X[t]; s2 += X[t] * X[t];
            if (X[t] < mn) mn = X[t];
            if (X[t] > mx) mx = X[t];
            if (fabs(X[t]) > mxa) mxa = fabs(X[t]);
            if (fabs(X[t]) > 3.0) c4 += 1.0;
        }
        double mean = s / 64.0;
        double var = s2 / 64.0 - mean * mean;
        double sdv = var > 0 ? sqrt(var) : 0.0;
        double ds = 0, ds2 = 0, mxd = 0, mxd2 = 0, cd2 = 0;
        for (int t = 0; t < 63; t++) {
            dx[t] = X[t + 1] - X[t];
            ds += dx[t]; ds2 += dx[t] * dx[t];
            if (fabs(dx[t]) > mxd) mxd = fabs(dx[t]);
            if (fabs(dx[t]) > 2.0) cd2 += 1.0;
        }
        double dmean = ds / 63.0;
        double dvar = ds2 / 63.0 - dmean * dmean;
        double dsdv = dvar > 0 ? sqrt(dvar) : 0.0;
        for (int t = 0; t < 62; t++) {
            d2[t] = dx[t + 1] - dx[t];
            if (fabs(d2[t]) > mxd2) mxd2 = fabs(d2[t]);
        }
        double mags[8], msum = 0, mmax = 0;
        for (int kk = 1; kk <= 8; kk++) {
            double re = 0, im = 0;
            for (int t = 0; t < 64; t++) {
                double ang = 2.0 * M_PI * kk * t / 64.0;
                re += X[t] * cos(ang);
                im -= X[t] * sin(ang);
            }
            mags[kk - 1] = sqrt(re * re + im * im) / 32.0;
            msum += mags[kk - 1];
            if (mags[kk - 1] > mmax) mmax = mags[kk - 1];
        }
        F[0] = mean; F[1] = sdv; F[2] = mn; F[3] = mxa; F[4] = c4; F[5] = mx - mn;
        F[6] = dmean; F[7] = dsdv; F[8] = mxd; F[9] = mxd2; F[10] = cd2;
        for (int j = 0; j < 8; j++) F[11 + j] = mags[j];
        F[19] = mmax; F[20] = mmax / (msum + 1e-9);
        double sc[256];
        int Cc = C;
        for (int c = 0; c < Cc; c++) {
            double v = b[c];
            for (int j = 0; j < NF; j++) {
                double z = ((F[j] - (double)mu[j]) / ((double)sd[j] > 1e-8 ? (double)sd[j] : 1e-8));
                v += z * (double)W[(long)j * Cc + c];
            }
            sc[c] = v;
        }
        best = 0;
        for (int c = 1; c < Cc; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```