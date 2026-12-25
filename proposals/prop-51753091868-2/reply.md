```hypothesis
Family: label-resid — second-difference residual statistics + logistic head, for windows of ordered byte samples.
The three anomaly types all break local smoothness of a noisy sinusoid: a spike gives a huge |x[i]-2x[i-1]+x[i-2]| at one
sample, a level shift gives large one-sided d2 at the two shift points plus a sustained offset in d1, a frequency change
gives sustained changes in d1 statistics. A handful of scalar features (mean/max/min of d2, mean/std of d1, range/mean of
the raw window) should separate the 10% anomalous windows almost linearly, so a small logistic model on top should match
or beat label-linear (which must learn the same structure from 64 one-hot byte tables) at a fraction of the per-item cost
(~11 features vs 64 table lookups). Risks: if the dev distribution differs from train (different noise), standardization
could mislead; if it does not reach label-linear dev accuracy, the feature set misses the anomaly geometry and the family
should be dropped.
```
```python
"""label-resid: local-residual feature family for fixed-length ordered byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features per window (raw byte values as floats):
  mean/meanabs/max/min/maxpos of second differences d2[i]=v[i+2]-2v[i+1]+v[i],
  mean/std/max/min of first differences d1[i]=v[i+1]-v[i],
  mean and range of v.
Logistic regression (2 classes) on standardized features, full-batch Adam, L2.
Weights: int32 magic 0x52454944 ("REID"), F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

SEED, LR, L2, EPOCHS = 1, 0.05, 1e-3, 500


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64)
    d1 = v[:, 1:] - v[:, :-1]
    d2 = v[:, 2:] - 2.0 * v[:, 1:-1] + v[:, :-2]
    F = np.stack([
        d2.mean(1), np.abs(d2).mean(1), d2.max(1), d2.min(1),
        np.maximum(np.abs(d2).max(1), np.abs(d2.min(1))),
        d1.mean(1), d1.std(1), d1.max(1), d1.min(1),
        v.mean(1), v.max(1) - v.min(1),
    ], axis=1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    n = F.shape[0]
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    rng = np.random.default_rng(SEED)
    W = np.zeros((F.shape[1], C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(EPOCHS):
        S = Z @ W + b
        S -= S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        t += 1
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x52454944, F.shape[1], C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-resid: ./infer weights.bin in.rec N
 * Reads N records of d bytes each, computes residual features, argmax over standardized logistic scores.
 * Weights: int32 magic 0x52454944, F, C, unused; float32 mu[F], sd[F], W[F][C], b[C]. Output: one byte per record. */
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

#define MAXF 16

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x52454944) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F < 1 || F > MAXF || C < 1 || C > 256 || nw != 16 + 4L * (2 * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float v[4096], d1[4096], d2[4096], feat[MAXF], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < 3 || k > sizeof v) { fprintf(stderr, "bad record length %u\n", k); return 3; }
        long L = k;
        for (long j = 0; j < L; j++) v[j] = (float)xi[j];
        for (long j = 0; j + 1 < L; j++) d1[j] = v[j + 1] - v[j];
        for (long j = 0; j + 2 < L; j++) d2[j] = v[j + 2] - 2.0f * v[j + 1] + v[j];
        long n1 = L - 1, n2 = L - 2;
        float m2 = 0, ab2 = 0, mx2 = -1e30f, mn2 = 1e30f, mx2a = 0;
        for (long j = 0; j < n2; j++) {
            m2 += d2[j]; ab2 += d2[j] > 0 ? d2[j] : -d2[j];
            if (d2[j] > mx2) mx2 = d2[j];
            if (d2[j] < mn2) mn2 = d2[j];
            float a = d2[j] > 0 ? d2[j] : -d2[j];
            if (a > mx2a) mx2a = a;
        }
        m2 /= (float)n2; ab2 /= (float)n2;
        float m1 = 0, v1 = 0, mx1 = -1e30f, mn1 = 1e30f;
        for (long j = 0; j < n1; j++) m1 += d1[j];
        m1 /= (float)n1;
        for (long j = 0; j < n1; j++) { float e = d1[j] - m1; v1 += e * e; if (d1[j] > mx1) mx1 = d1[j]; if (d1[j] < mn1) mn1 = d1[j]; }
        v1 /= (float)n1;
        float mv = 0, mxv = -1e30f, mnv = 1e30f;
        for (long j = 0; j < L; j++) { mv += v[j]; if (v[j] > mxv) mxv = v[j]; if (v[j] < mnv) mnv = v[j]; }
        mv /= (float)L;
        feat[0] = m2; feat[1] = ab2; feat[2] = mx2; feat[3] = mn2; feat[4] = mx2a;
        feat[5] = m1; feat[6] = v1; feat[7] = mx1; feat[8] = mn1;
        feat[9] = mv; feat[10] = mxv - mnv;
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int j = 0; j < F; j++) {
            float z = (feat[j] - mu[j]) / sd[j];
            for (int c = 0; c < C; c++) s[c] += z * W[(long)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```