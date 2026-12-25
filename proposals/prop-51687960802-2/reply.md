```hypothesis
Family: label-feat-logit — a fixed feature extractor + logistic head ("features, not pixels"). The card says anomalies are an injected spike (+-8sd), a level shift (+6sd), or a frequency change on noisy 64-sample sinusoids. Raw-byte linear/MLP families must rediscover derivatives and spectral ratios from 64 z-scored byte tables; instead I extract directly, in both train and infer: max/mean |first difference| and second difference (spikes), late-minus-early half means (level shifts), overall std/max, and energy fractions in the 8 lowest DFT bins normalized by total power (frequency changes move energy across bins). 16 features, standardized, class-weighted softmax regression trained with Adam.
Expectation: well above majority and above label-linear on dev accuracy (features align with the three injection types), with far fewer instructions per item (one pass, ~16 dot products vs 64 table lookups × 2 classes plus training-scale weights). Falsification: if dev accuracy of this family does not exceed the label-linear number (and cost is not proportionally lower), the injection types are not captured by these statistics and the family should be dropped.
```

```python
"""Feature-based logistic family for the anomaly card (and similar fixed-size byte label tasks).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Decode bytes to s = x/255*8-4, extract 16 double features (diff stats, half means, DFT bin energy
fractions k=1..8), standardize on train, class-weighted softmax regression, Adam, minibatch 128.
weights.bin: int32 magic 0x46454131, nfeat, C, 0; then float64 mu[nf], sd[nf], W[nf][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 0.02, 1e-4, 128, 80
NF = 16


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X, d):
    s = (X[:, :d].astype(np.float64) / 255.0) * 8.0 - 4.0
    d1 = np.diff(s, axis=1)
    d2 = np.diff(s, 2, axis=1)
    t = np.arange(s.shape[1], dtype=np.float64)
    tot = (s * s).sum(1) / s.shape[1] + 1e-9
    cols = [np.abs(d1).max(1), np.abs(d1).mean(1), d1.max(1), -d1.min(1),
            np.abs(d2).max(1), s[:, s.shape[1] // 2:].mean(1) - s[:, : s.shape[1] // 2].mean(1),
            s.std(1), np.abs(s).max(1)]
    for k in range(1, 9):
        ang = 2.0 * math.pi * k * t / s.shape[1]
        re = s @ np.cos(ang) / s.shape[1]
        im = s @ np.sin(ang) / s.shape[1]
        cols.append((re * re + im * im) / tot)
    return np.stack(cols, axis=1)[:, :NF]


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(X, d)
    n, nf = F.shape
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    cw = n / (C * np.maximum(cnt, 1.0))
    rng = np.random.default_rng(SEED)
    W = np.zeros((nf, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            zb, yy = Z[idx], y[idx]
            S = zb @ W + b
            S = S - S.max(1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P *= cw[yy][:, None]
            P /= len(yy)
            gW = zb.T @ P + L2 * W
            gb = P.sum(0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x46454131, nf, C, 0)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W.astype("<f8").tobytes() + b.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Feature logistic family: ./infer weights.bin in.rec N
 * Recomputes the same 16 double features per 64-byte record as train.py, standardizes with stored
 * mu/sd, argmax of W^T z + b. Format: int32 magic 0x46454131, nfeat, C, 0; f64 mu[nf], sd[nf],
 * W[nf][C], b[C]. Output: one byte per record (class index). */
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

#define NF 16

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf, C, pad;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&pad, wb + 12, 4);
    if (magic != 0x46454131 || nf != NF || C < 2 || C > 256 || pad != 0 ||
        nw != 16 + 8L * (2L * nf + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 16);
    const double *sd = mu + nf;
    const double *W = sd + nf;
    const double *B = W + (long)nf * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double s[64], d1[63], d2[62], f[NF], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        for (int t = 0; t < 64; t++) s[t] = (double)xi[t] / 255.0 * 8.0 - 4.0;
        double maxa1 = -1e30, mean1 = 0.0, max1 = -1e30, min1 = 1e30, maxa2 = -1e30;
        for (int t = 0; t < 63; t++) {
            d1[t] = s[t + 1] - s[t];
            double a = fabs(d1[t]);
            if (a > maxa1) maxa1 = a;
            mean1 += a;
            if (d1[t] > max1) max1 = d1[t];
            if (d1[t] < min1) min1 = d1[t];
        }
        mean1 /= 63.0;
        for (int t = 0; t < 62; t++) {
            d2[t] = d1[t + 1] - d1[t];
            double a = fabs(d2[t]);
            if (a > maxa2) maxa2 = a;
        }
        double mh = 0.0, fh = 0.0, mean = 0.0, var = 0.0, maxa = 0.0;
        for (int t = 0; t < 64; t++) {
            if (t >= 32) mh += s[t]; else fh += s[t];
            mean += s[t];
            if (fabs(s[t]) > maxa) maxa = fabs(s[t]);
        }
        mh /= 32.0; fh /= 32.0; mean /= 64.0;
        for (int t = 0; t < 64; t++) var += (s[t] - mean) * (s[t] - mean);
        double sdv = sqrt(var / 64.0);
        double tot = 0.0;
        for (int t = 0; t < 64; t++) tot += s[t] * s[t];
        tot = tot / 64.0 + 1e-9;
        f[0] = maxa1; f[1] = mean1; f[2] = max1; f[3] = -min1;
        f[4] = maxa2; f[5] = mh - fh; f[6] = sdv; f[7] = maxa;
        for (int kk = 1; kk <= 8; kk++) {
            double re = 0.0, im = 0.0;
            for (int t = 0; t < 64; t++) {
                double ang = 2.0 * M_PI * (double)kk * (double)t / 64.0;
                re += s[t] * cos(ang);
                im += s[t] * sin(ang);
            }
            re /= 64.0; im /= 64.0;
            f[7 + kk] = (re * re + im * im) / tot;
        }
        for (int j = 0; j < NF; j++) f[j] = (f[j] - mu[j]) / sd[j];
        int best = 0;
        for (int c = 0; c < C; c++) {
            double v = B[c];
            for (int j = 0; j < NF; j++) v += f[j] * W[(long)j * C + c];
            sc[c] = v;
            if (c > 0 && v > sc[best]) best = c;
        }
        unsigned char ob = (unsigned char)best;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&ob, 1, 1, stdout);
    }
    return 0;
}
```