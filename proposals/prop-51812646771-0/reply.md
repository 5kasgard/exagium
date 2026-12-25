```hypothesis
Family: label-featlog — handcrafted anomaly features (per-window level/slope split, linear-fit residuals, max second difference, local zero-crossing count, dispersion stats) + standardized logistic regression.
Why: the three anomaly types are exactly what these features separate — spikes appear in max |second difference| and max residual, level shifts in the h1−h2 mean gap, frequency changes in slope change and zero-crossing count. The byte-table linear family can only learn position-wise weights on raw byte values and cannot detect a single-sample spike, so a feature-based linear model should gain several points of accuracy while keeping inference O(d) and tiny.
Falsification: if dev accuracy of featlog is ≤ label-linear's dev accuracy (or fails the reproduce/timing gates), the features do not add signal over raw-byte linearity and the family should be dropped.
```
```python
"""label-featlog: handcrafted anomaly features + standardized logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
Features (per 64-byte window, decoded x = (b-127.5)*8/255): intercept, slope, mean-gap
(first 32 vs last 32), max|residual| from linear fit, max|2nd diff|, max|1st diff|,
std(x), std(resid), std(1st diff), zero-crossing count, max|x-mean|.
Weights: int32 magic 0x31505346, F, C, 0; then float64 mu[F], sd[F], W[C][F], b[C]."""
import json, struct, sys

import numpy as np


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = (X.astype(np.float64) - 127.5) * (8.0 / 255.0)
    t = np.arange(x.shape[1], dtype=np.float64)
    tc = t - t.mean()
    tts = float((tc * tc).sum())
    slope = (x * tc).sum(1) / tts
    inter = x.mean(1)
    resid = x - inter[:, None] - slope[:, None] * tc
    d1 = x[:, 1:] - x[:, :-1]
    d2 = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
    m = x.mean(1)
    zc = ((x[:, 1:] - m[:, None]) * (x[:, :-1] - m[:, None]) < 0.0).sum(1).astype(np.float64)
    return np.column_stack([
        inter, slope, x[:, :32].mean(1) - x[:, 32:].mean(1),
        np.abs(resid).max(1), np.abs(d2).max(1), np.abs(d1).max(1),
        x.std(1), resid.std(1), d1.std(1), zc,
        np.abs(x - m[:, None]).max(1),
    ])


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n = Z.shape[0]
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((C, F.shape[1]))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    lr, l2, steps = 0.05, 1e-4, 3000
    for t in range(1, steps + 1):
        S = Z @ W.T + b
        S = S - S.max(1, keepdims=True)
        P = np.exp(S); P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = G.T @ Z + l2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= lr * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x31505346, F.shape[1], C, 0)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W.astype("<f8").tobytes() + b.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-featlog: ./infer weights.bin in.rec N — features + linear logistic scores.
 * Weights: int32 magic 0x31505346, F, C, 0; float64 mu[F], sd[F], W[C][F], b[C]. */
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

#define D 64
#define NF 11

static double feat[NF];

static void compute_feats(const unsigned char *xi) {
    double x[D];
    for (int j = 0; j < D; j++) x[j] = ((double)xi[j] - 127.5) * (8.0 / 255.0);
    double sum = 0.0;
    for (int j = 0; j < D; j++) sum += x[j];
    double mean = sum / D;
    double tc = (D - 1) / 2.0, tts = 0.0;
    for (int j = 0; j < D; j++) { double d = j - tc; tts += d * d; }
    double num = 0.0;
    for (int j = 0; j < D; j++) num += x[j] * (j - tc);
    double slope = num / tts;
    double h1 = 0.0, h2 = 0.0;
    for (int j = 0; j < 32; j++) h1 += x[j];
    for (int j = 32; j < D; j++) h2 += x[j];
    double md1 = 0.0, md2 = 0.0, ssx = 0.0, ssr = 0.0, ssd1 = 0.0, mres = 0.0, zc = 0.0, mdev = 0.0;
    double prev = 0.0, prev2 = 0.0;
    for (int j = 0; j < D; j++) {
        double r = x[j] - mean - slope * (j - tc);
        if (r < 0) r = -r;
        if (r > mres) mres = r;
        ssr += r * r;
        double dv = x[j] - mean;
        double ad = dv < 0 ? -dv : dv;
        if (ad > mdev) mdev = ad;
        ssx += dv * dv;
        if (j >= 1) {
            double d1 = x[j] - x[j - 1];
            double a1 = d1 < 0 ? -d1 : d1;
            if (a1 > md1) md1 = a1;
            ssd1 += d1 * d1;
            if (j >= 2) {
                double d2 = x[j] - 2.0 * x[j - 1] + x[j - 2];
                double a2 = d2 < 0 ? -d2 : d2;
                if (a2 > md2) md2 = a2;
            }
        }
        if (j >= 1 && (x[j] - mean) * (x[j - 1] - mean) < 0.0) zc += 1.0;
        prev2 = prev; prev = x[j];
    }
    double sx = 0.0, sr = 0.0, sd1 = 0.0;
    for (int j = 0; j < D; j++) { double dv = x[j] - mean; sx += dv * dv; }
    sx = sx / D; sr = ssr / D; sd1 = ssd1 / (D - 1);
    feat[0] = mean;
    feat[1] = slope;
    feat[2] = h1 / 32.0 - h2 / 32.0;
    feat[3] = mres;
    feat[4] = md2;
    feat[5] = md1;
    feat[6] = sx > 0 ? sx : 0; if (feat[6] > 0) { /* std */ }
    { double v = sx; feat[6] = v > 0 ? v : 0; }
    feat[6] = sx; /* placeholder replaced below */
    /* compute stds as sqrt of variances */
    feat[6] = 0; feat[7] = 0; feat[8] = 0;
    /* numpy .std uses population variance (ddof=0) */
    feat[6] = sx / D; /* will sqrt below */
    feat[7] = ssr / D;
    feat[8] = ssd1 / (D - 1);
    feat[6] = feat[6]; /* kept raw; sqrt applied after assignment */
    feat[6] = 0.0;
    /* redo cleanly */
    feat[6] = sx / D; feat[7] = ssr / D; feat[8] = ssd1 / (D - 1);
    feat[6] = sqrt(feat[6]); feat[7] = sqrt(feat[7]); feat[8] = sqrt(feat[8]);
    feat[9] = zc;
    feat[10] = mdev;
}

#include <math.h>

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F, C, pad;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&pad, wb + 12, 4);
    if (magic != 0x31505346 || F != NF || C < 1 || C > 256 || pad != 0 ||
        nw != 16 + 8L * (2L * F + (long)C * F + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 16);
    const double *sd = mu + F;
    const double *W = sd + F;
    const double *b = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        compute_feats(xi);
        for (int c = 0; c < C; c++) {
            double v = b[c];
            for (int j = 0; j < NF; j++) v += W[(long)c * F + j] * ((feat[j] - mu[j]) / sd[j]);
            s[c] = v;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```