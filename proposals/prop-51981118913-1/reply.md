```hypothesis
Family: label-anoth (hand-crafted anomaly features + logistic head, stored as float weights).
Sinusoid windows with injected anomalies are almost linearly separable in a small feature space: a
spike shows as a huge second difference; a level shift shows in half/window mean differences; a
frequency change shows as local jaggedness (mean |d1|, |d2| per quarter) without changing global sd.
So 17 scalar features (max|d2|, max|d1|, half-mean gap, sd, range, per-quarter mean|d1| and mean|d2|,
max deviation, overall mean|d1|/|d2|, best 8-vs-8 sliding mean gap), z-scored on train, feed a
2-class logistic model. Inference is ~20 flops per feature over precomputed diffs, so cost should be
a few hundred instructions per item, far below label-linear's 2394, with accuracy near the
feature-based frontier (anomfeat reached 0.978 at 8789). If dev accuracy stays at or below the
majority floor region (<0.92) or below label-linear, the feature set misses the anomaly types and
the family fails.
```
```python
"""label-anoth: hand-crafted anomaly features + logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no rng needed)
Features (decoded x = b*8/255 - 4, float64):
 0 max|d2|, 1 max|d1|, 2 mean(x[0:32])-mean(x[32:]), 3 sd(x), 4 max-min,
 5..8 mean|d1| per quarter (15 diffs each), 9..12 mean|d2| per quarter (14 each),
 13 max|x-mean|, 14 mean|d2|, 15 mean|d1|, 16 max_i |mean(x[i:i+8])-mean(x[i+8:i+16])|
Z-scored by train mean/sd, then full-batch Adam logistic regression, L2 1e-3, 3000 steps.
weights.bin: int32 magic 0x414E4F31, F, C; float32 mu[F], sd[F], W[F*C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC, F, LR, L2, STEPS = 0x414E4F31, 17, 0.05, 1e-3, 3000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    n, d = X.shape
    d1 = X[:, 1:] - X[:, :-1]
    d2 = X[:, 2:] - 2.0 * X[:, 1:-1] + X[:, :-2]
    m2 = X.mean(1, keepdims=True)
    cols = [np.abs(d2).max(1), np.abs(d1).max(1),
            X[:, :32].mean(1) - X[:, 32:].mean(1),
            X.std(1), X.max(1) - X.min(1)]
    for q in range(4):
        s = slice(q * 16, (q + 1) * 16)
        cols.append(np.abs(d1[:, s][:, :15]).mean(1))
    for q in range(4):
        s = slice(q * 16, (q + 1) * 16)
        cols.append(np.abs(d2[:, s][:, :14]).mean(1))
    cols.append(np.abs(X - m2).max(1))
    cols.append(np.abs(d2).mean(1))
    cols.append(np.abs(d1).mean(1))
    c = np.concatenate([np.zeros((n, 1)), X], axis=1).cumsum(1)
    m8 = (c[:, 8:] - c[:, :-8]) / 8.0          # mean(x[i:i+8]), i=0..56
    cols.append(np.abs(m8[:, 8:] - m8[:, :-8]).max(1))  # i=0..48
    return np.stack(cols, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    X = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    Z = feats(X)
    mu, sd = Z.mean(0), Z.std(0)
    sd[sd == 0.0] = 1.0
    Zs = (Z - mu) / sd
    n = Zs.shape[0]
    W = np.zeros((F, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.eye(C)[y]
    for t in range(1, STEPS + 1):
        S = Zs @ W + b
        S -= S.max(1, keepdims=True)
        P = np.exp(S); P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = Zs.T @ G + L2 * W
        gb = G.sum(0)
        for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, F, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anoth: ./infer weights.bin in.rec N
 * Features must match train.py exactly (decoded x = b*8/255 - 4, double math).
 * weights.bin: int32 magic 0x414E4F31, F, C; float32 mu[F], sd[F], W[F*C], b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define FEAT 17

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

static double fabs1(double v) { return v < 0 ? -v : v; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x414E4F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != FEAT || C != 2 || nw != 12L + 4L * (F + F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 3), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[D], d1[D - 1], d2[D - 2], m8[D - 7], feat[FEAT];
    unsigned char best = 1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double sum = 0, mn = 1e30, mx = -1e30;
        for (int j = 0; j < D; j++) {
            v[j] = xi[j] * (8.0 / 255.0) - 4.0;
            sum += v[j];
            if (v[j] < mn) mn = v[j];
            if (v[j] > mx) mx = v[j];
        }
        double mean = sum / D, vsum = 0;
        for (int j = 0; j < D; j++) { double e = v[j] - mean; vsum += e * e; }
        double sdv = vsum / D;
        for (int j = 0; j < D - 1; j++) d1[j] = v[j + 1] - v[j];
        for (int j = 0; j < D - 2; j++) d2[j] = v[j + 2] - 2.0 * v[j + 1] + v[j];
        double mx1 = 0, mx2 = 0;
        for (int j = 0; j < D - 1; j++) { double a = fabs1(d1[j]); if (a > mx1) mx1 = a; }
        for (int j = 0; j < D - 2; j++) { double a = fabs1(d2[j]); if (a > mx2) mx2 = a; }
        double lh = 0, rh = 0, maxdev = 0;
        for (int j = 0; j < 32; j++) lh += v[j];
        for (int j = 32; j < D; j++) rh += v[j];
        for (int j = 0; j < D; j++) { double a = fabs1(v[j] - mean); if (a > maxdev) maxdev = a; }
        feat[0] = mx2; feat[1] = mx1; feat[2] = lh / 32.0 - rh / 32.0;
        feat[3] = sdv; feat[4] = mx - mn;
        for (int q = 0; q < 4; q++) {
            double s1 = 0, s2 = 0;
            for (int j = q * 16; j < q * 16 + 15; j++) s1 += fabs1(d1[j]);
            for (int j = q * 16; j < q * 16 + 14; j++) s2 += fabs1(d2[j]);
            feat[5 + q] = s1 / 15.0; feat[9 + q] = s2 / 14.0;
        }
        feat[13] = maxdev;
        double a2 = 0, a1 = 0;
        for (int j = 0; j < D - 2; j++) a2 += fabs1(d2[j]);
        for (int j = 0; j < D - 1; j++) a1 += fabs1(d1[j]);
        feat[14] = a2 / (D - 2); feat[15] = a1 / (D - 1);
        for (int j = 0; j < D - 7; j++) m8[j] = 0;
        for (int j = 0; j < D; j++)
            for (int t = 0; t < 8; t++)
                if (j - t >= 0 && j - t < D - 7) m8[j - t] += v[j] / 8.0;
        double msl = 0;
        for (int j = 0; j + 8 < D - 7; j++) {
            double a = fabs1(m8[j + 8] - m8[j]);
            if (a > msl) msl = a;
        }
        feat[16] = msl;
        double sc[2];
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++)
                s += W[(long)j * C + c] * (double)((feat[j] - mu[j]) / sd[j]);
            sc[c] = s;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```