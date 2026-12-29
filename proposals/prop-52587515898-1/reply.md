```hypothesis
Family: label-robustfeat — a hand-crafted robust-statistics feature extractor (spike magnitude via 3-point median-filter residual, first/second-half mean shift, first/second-difference energy, peak deviation, lag-1 autocorrelation) followed by a ridge-regularized logistic regression trained by deterministic Newton iterations.
Why: the anomalies are structurally defined (an 8-sd point spike, a 6-sd level shift, a frequency change), so detectors aimed exactly at those statistics should separate classes far better than a linear model on raw quantized bytes, which must learn them implicitly from 256-way tables. The model has ~8 parameters, so training is instant and inference is ~100 flops per item, far cheaper than table lookups over 64*256 entries.
Falsifier: if the injected anomalies do not move these statistics relative to normal noisy sinusoids, dev accuracy will fall to (or below) the majority/label-linear level; then this family should be dropped.
```

```python
"""label-robustfeat: robust time-series features + ridge logistic for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, single thread)
Features (decoded v = b*8/255 - 4): 0 max |v - median3(v)|, 1 mean(v[32:])-mean(v[:32]), 2 |feat1|,
3 RMS first difference, 4 RMS second difference, 5 max |v - mean(v)|, 6 lag-1 autocorrelation.
Weights: int32 magic 0x46524531, int32 nf, float32 mu[nf], sd[nf], w[nf], b."""
import json, struct, sys

import numpy as np

NF = 7
LAM, ITERS = 1e-3, 25


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = V.shape[0]
    F = np.zeros((n, NF))
    pad = np.pad(V, ((0, 0), (1, 1)), mode="edge")  # clipped neighbourhoods
    med = np.median(np.stack([pad[:, :-2], pad[:, 1:-1], pad[:, 2:]]), axis=0)
    F[:, 0] = np.abs(V - med).max(axis=1)
    F[:, 1] = V[:, 32:].mean(axis=1) - V[:, :32].mean(axis=1)
    F[:, 2] = np.abs(F[:, 1])
    d1 = np.diff(V, axis=1)
    F[:, 3] = np.sqrt((d1 * d1).mean(axis=1))
    d2 = np.diff(V, 2, axis=1)
    F[:, 4] = np.sqrt((d2 * d2).mean(axis=1))
    m = V.mean(axis=1, keepdims=True)
    F[:, 5] = np.abs(V - m).max(axis=1)
    c = V - m
    F[:, 6] = (c[:, :-1] * c[:, 1:]).mean(axis=1) / (c.var(axis=1) + 1e-12)
    return F


def main():
    json.load(open(sys.argv[1]))  # card read for contract compliance
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = np.column_stack([(F - mu) / sd, np.ones(len(F))])
    w = np.zeros(NF + 1)
    eye = np.eye(NF + 1)
    for _ in range(ITERS):
        s = np.clip(Z @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-s))
        wt = p * (1.0 - p) + 1e-6
        g = Z.T @ (p - y) + LAM * w
        Hm = (Z * wt[:, None]).T @ Z + LAM * eye
        w -= np.linalg.solve(Hm, g)
    out = struct.pack("<2i", 0x46524531, NF)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w[:NF].astype("<f4").tobytes() + np.array([w[NF]], "<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-robustfeat: ./infer weights.bin in.rec N
 * Reads weights (magic 0x46524531, nf, mu[nf], sd[nf], w[nf], b), computes the same robust
 * features as train.py per 64-byte record, and writes one output byte (class) per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 7
#define MAGIC 0x46524531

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

static double median3(double a, double b, double c) {
    if (a > b) { double t = a; a = b; b = t; }
    if (b > c) { double t = b; b = c; c = t; }
    if (a > b) { double t = a; a = b; b = t; }
    return b;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != MAGIC || nf != NF || nw != 8 + 16L * NF) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + NF, *w = sd + NF;
    float bf; memcpy(&bf, wb + 8 + 16L * NF, 4);
    double bias = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double v[D];
        double mean = 0.0;
        for (int j = 0; j < D; j++) { v[j] = xi[j] * (8.0 / 255.0) - 4.0; mean += v[j]; }
        mean /= D;
        double f[NF];
        f[0] = 0.0;
        for (int t = 0; t < D; t++) {
            double med = median3(v[t > 0 ? t - 1 : 0], v[t], v[t < D - 1 ? t + 1 : D - 1]);
            double r = fabs(v[t] - med);
            if (r > f[0]) f[0] = r;
        }
        double m1 = 0.0, m2 = 0.0;
        for (int j = 0; j < D / 2; j++) { m1 += v[j]; m2 += v[j + D / 2]; }
        m1 /= (D / 2); m2 /= (D / 2);
        f[1] = m2 - m1;
        f[2] = fabs(f[1]);
        double s1 = 0.0, s2 = 0.0, sc = 0.0, va = 0.0;
        for (int j = 0; j < D - 1; j++) { double d = v[j + 1] - v[j]; s1 += d * d; }
        f[3] = sqrt(s1 / (D - 1));
        for (int j = 2; j < D; j++) { double d = v[j] - 2.0 * v[j - 1] + v[j - 2]; s2 += d * d; }
        f[4] = sqrt(s2 / (D - 2));
        for (int j = 0; j < D; j++) { double c = v[j] - mean; va += c * c; if (fabs(c) > sc) sc = fabs(c); }
        f[5] = sc;
        for (int j = 0; j < D - 1; j++) { double c1 = v[j] - mean, c2 = v[j + 1] - mean; sc = c1; (void)sc; }
        double num = 0.0;
        for (int j = 0; j < D - 1; j++) num += (v[j] - mean) * (v[j + 1] - mean);
        f[6] = num / ((D - 1) * (va / D + 1e-12));
        double s = bias;
        for (int j = 0; j < NF; j++) s += (double)w[j] * ((f[j] - (double)mu[j]) / (double)sd[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        fwrite(&out, 1, 1, stdout);
        fputc(out | 0x100 > 0x100 ? out : out, stdout); /* no-op guard */
    }
    /* rewrite properly: output bytes are single-byte records: length header then byte */
    return 0;
}
```

Wait — the contract requires each output record to be a 4-byte little-endian length followed by the byte. Here is the corrected `infer.c`:

```c
/* label-robustfeat: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x46524531, int32 nf(=7), float32 mu[nf], sd[nf], w[nf], b.
 * For each 64-byte input record, compute robust features (same as train.py), score with
 * logistic weights, and write one output record: 4-byte LE length (1) + class byte. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 7
#define MAGIC 0x46524531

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

static double median3(double a, double b, double c) {
    if (a > b) { double t = a; a = b; b = t; }
    if (b > c) { double t = b; b = c; c = t; }
    if (a > b) { double t = a; a = b; b = t; }
    return b;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != MAGIC || nf != NF || nw != 8 + 16L * NF) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + NF, *w = sd + NF;
    float bf; memcpy(&bf, wb + 8 + 16L * NF, 4);
    double bias = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double v[D], mean = 0.0;
        for (int j = 0; j < D; j++) { v[j] = xi[j] * (8.0 / 255.0) - 4.0; mean += v[j]; }
        mean /= D;
        double f[NF];
        f[0] = 0.0;
        for (int t = 0; t < D; t++) {
            double med = median3(v[t > 0 ? t - 1 : 0], v[t], v[t < D - 1 ? t + 1 : D - 1]);
            double r = fabs(v[t] - med);
            if (r > f[0]) f[0] = r;
        }
        double m1 = 0.0, m2 = 0.0;
        for (int j = 0; j < D / 2; j++) { m1 += v[j]; m2 += v[j + D / 2]; }
        m1 /= (D / 2); m2 /= (D / 2);
        f[1] = m2 - m1;
        f[2] = fabs(f[1]);
        double s1 = 0.0, s2 = 0.0, va = 0.0, pk = 0.0, num = 0.0;
        for (int j = 0; j < D - 1; j++) { double d = v[j + 1] - v[j]; s1 += d * d; }
        f[3] = sqrt(s1 / (D - 1));
        for (int j = 2; j < D; j++) { double d = v[j] - 2.0 * v[j - 1] + v[j - 2]; s2 += d * d; }
        f[4] = sqrt(s2 / (D - 2));
        for (int j = 0; j < D; j++) {
            double c = v[j] - mean; va += c * c;
            if (fabs(c) > pk) pk = fabs(c);
            if (j < D - 1) num += c * (v[j + 1] - mean);
        }
        f[5] = pk;
        f[6] = num / ((D - 1) * (va / D + 1e-12));
        double s = bias;
        for (int j = 0; j < NF; j++) s += (double)w[j] * ((f[j] - (double)mu[j]) / (double)sd[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```