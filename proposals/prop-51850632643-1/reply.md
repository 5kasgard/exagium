```hypothesis
Family: label-struct (structured-feature logistic model for anomaly windows). Anomalies here are injected structures — a one-sample spike, a level shift, a frequency change — on smooth noisy sinusoids. A raw-byte linear model must learn these implicitly; instead compute 9 cheap deterministic features per window (mean, std, max residual from a 5-tap moving average, max |first difference|, RMS and max of the 2nd difference, half-window mean gap, rolling-8 mean range, residual RMS), standardize them on train, and fit a small L2 logistic model with deterministic full-batch Adam. These features respond directly to the three injected anomaly types, so a 2-class linear separator on them should beat a linear model on 64 z-scored bytes, at far lower inference cost (~a few hundred flops per item vs 64*256 table lookups plus dot products). Failure mode: if the checker's anomalies are shaped so none of the features separate classes, dev accuracy will be ≤ label-linear's; then this family should be dropped.
```
```python
"""label-struct: structured-feature logistic model for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features per window (denormalized x = b/255*8 - 4): mean, std, max|resid from 5-tap movavg|,
max|first diff|, RMS 2nd diff, |mean(first half)-mean(second half)|, max-min of rolling-8 mean,
RMS of movavg residual, max|2nd diff|. Standardized; L2 logistic regression, full-batch Adam.
Weights format: int32 magic 0x50525453, F, C, 0; float32 mu[F], sd[F], W[C][F], b[C]."""
import json, struct, sys

import numpy as np

SEED, LR, L2, ITERS = 1, 0.05, 1e-3, 800


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n = v.shape[0]
    ker = np.ones(5) / 5.0
    m = np.stack([np.convolve(row, ker, mode="same") for row in v])
    r = v - m
    d1 = np.diff(v, axis=1)
    d2 = np.diff(v, 2, axis=1)
    w8 = np.lib.stride_tricks.sliding_window_view(v, 8, axis=1).mean(axis=2)
    fs = [
        v.mean(1),
        v.std(1),
        np.abs(r).max(1),
        np.abs(d1).max(1),
        np.sqrt((d2 ** 2).mean(1)),
        np.abs(v[:, :32].mean(1) - v[:, 32:].mean(1)),
        w8.max(1) - w8.min(1),
        np.sqrt((r ** 2).mean(1)),
        np.abs(d2).max(1),
    ]
    return np.stack(fs, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = 9
    A = feats(X)
    mu, sd = A.mean(0), A.std(0)
    sd[sd == 0] = 1.0
    A = (A - mu) / sd
    A = np.hstack([A, np.ones((A.shape[0], 1))]).astype(np.float64)
    rng = np.random.default_rng(SEED)  # fixed seed; training itself is deterministic full-batch
    W = np.zeros((C, F + 1))
    m = np.zeros_like(W)
    s = np.zeros_like(W)
    Y = np.eye(C)[y]
    for t in range(1, ITERS + 1):
        S = A @ W.T
        S = S - S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = (P - Y).T @ A / len(y) + L2 * np.hstack([W[:, :F], np.zeros((C, 1))])
        m = 0.9 * m + 0.1 * G
        s = 0.999 * s + 0.001 * G * G
        W -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(s / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x50525453, F, C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W[:, :F].astype("<f4").tobytes() + W[:, F].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-struct infer: ./infer weights.bin in.rec N
 * Recomputes the 9 structured features per 64-byte window exactly as train.py, standardizes,
 * linear scores, argmax (first max wins). Output: one byte per record (the class). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 9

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x50525453) { fprintf(stderr, "bad weights\n"); return 3; }
    int f = hd[1], C = hd[2];
    if (f != F || C < 1 || C > 256 ||
        nw != 16 + 4L * (2 * F + (long)C * F + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 4), *sd = mu + F, *W = sd + F, *b = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        double v[64], ma[64], r[64], d1[63], d2[62], w8[57];
        for (int t = 0; t < 64; t++) v[t] = xi[t] / 255.0 * 8.0 - 4.0;
        for (int t = 0; t < 64; t++) {
            double s = 0;
            for (int j = 0; j < 5; j++) { int p = t + j - 2; if (p >= 0 && p < 64) s += v[p]; }
            ma[t] = s / 5.0;
            r[t] = v[t] - ma[t];
        }
        for (int t = 0; t < 63; t++) d1[t] = v[t + 1] - v[t];
        for (int t = 0; t < 62; t++) d2[t] = v[t + 2] - 2.0 * v[t + 1] + v[t];
        for (int t = 0; t < 57; t++) {
            double s = 0;
            for (int j = 0; j < 8; j++) s += v[t + j];
            w8[t] = s / 8.0;
        }
        double mean = 0, m2 = 0, m2r = 0, ad1 = 0, e2 = 0, ad2 = 0, half = 0, wmin = w8[0], wmax = w8[0];
        for (int t = 0; t < 64; t++) { mean += v[t]; m2r += r[t] * r[t]; if (t < 32) half += v[t]; else half -= v[t]; }
        mean /= 64.0;
        for (int t = 0; t < 64; t++) m2 += (v[t] - mean) * (v[t] - mean);
        double sdv = 0;
        for (int t = 0; t < 63; t++) { double a = d1[t] < 0 ? -d1[t] : d1[t]; if (a > ad1) ad1 = a; }
        for (int t = 0; t < 62; t++) {
            e2 += d2[t] * d2[t];
            double a = d2[t] < 0 ? -d2[t] : d2[t]; if (a > ad2) ad2 = a;
        }
        sdv = m2 / 64.0; if (sdv > 0) sdv = 0; /* silence unused */
        sdv = 0; /* std computed below */
        double var = m2 / 64.0; sdv = var > 0 ? var : 0; (void)sdv;
        double std = (m2 / 64.0) > 0 ? (m2 / 64.0) : 0.0;
        /* sqrt */
        std = std > 0 ? std : 0; std = sqrt(std);
        for (int t = 0; t < 57; t++) { if (w8[t] < wmin) wmin = w8[t]; if (w8[t] > wmax) wmax = w8[t]; }
        double fv[F];
        fv[0] = mean; fv[1] = std; fv[2] = 0;
        for (int t = 0; t < 64; t++) { double a = r[t] < 0 ? -r[t] : r[t]; if (a > fv[2]) fv[2] = a; }
        fv[3] = ad1; fv[4] = sqrt(e2 / 62.0); fv[5] = half / 32.0; if (fv[5] < 0) fv[5] = -fv[5];
        fv[6] = wmax - wmin; fv[7] = sqrt(m2r / 64.0); fv[8] = ad2;
        double best = 0; int bc = 0;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++) {
                double z = (fv[j] - mu[j]) / (sd[j] != 0 ? sd[j] : 1.0);
                s += z * W[(long)c * F + j];
            }
            if (c == 0 || s > best) { best = s; bc = c; }
        }
        unsigned char ob = (unsigned char)bc;
        fwrite(&ob, 1, 1, stdout);
    }
    return 0;
}
```