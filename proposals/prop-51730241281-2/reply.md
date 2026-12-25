```hypothesis
Family: label-anomalyfeat — handcrafted statistical anomaly features (mean, std, roughness, max jump, split-half level/frequency shift, median residual, spike counts) + balanced logistic regression, all computed from raw bytes.
Why: anomalies here are injected spike / level shift / frequency change events, which are almost directly measurable by these statistics; a linear model on 12 well-chosen features should separate them far better than 64 per-byte z-score tables (label-linear), which must learn time-position-specific weights it cannot generalize from. Features are position-invariant, so they transfer across phase and frequency of the carrier sinusoid.
Cost: ~O(d) double-precision work per item with no 64x256 table lookups, so ns/item should be comparable to or lower than label-linear.
Failure mode: if the dev accuracy of this family is <= label-linear's (i.e., injected anomalies are not captured by window-level statistics, or imbalance handling hurts), the hypothesis is refuted.
```

```python
"""label-anomalyfeat: handcrafted window statistics + balanced logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features are position-invariant window statistics over dequantized bytes (v = x*8/255 - 4):
mean, std, mean|d1|, max|d1|, max|d2|, |split-mean diff|, |split-std diff|, split roughness diff,
max |v - median|, spike count (|z|>2.5), range, roughness/std.
Standardized, single-logit logistic regression with positive-class weighting, Adam, minibatch 64.
Weights file: int32 magic 0x414E4631, int32 nf, float32 mu[nf], sd[nf], w[nf], b."""
import json, math, struct, sys

import numpy as np

SEED, EPOCHS, LR, L2, BATCH = 1, 400, 0.05, 1e-3, 64


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(v, axis=1)
    d2 = np.diff(d1, axis=1)
    m1 = v[:, :32].mean(1); m2 = v[:, 32:].mean(1)
    s1 = v[:, :32].std(1); s2 = v[:, 32:].std(1)
    r1 = np.abs(d1[:, :31]).mean(1); r2 = np.abs(d1[:, 31:]).mean(1)
    mu = v.mean(1); sd = v.std(1) + 1e-9
    med = np.median(v, axis=1)
    F = [
        mu,
        sd,
        np.abs(d1).mean(1),
        np.abs(d1).max(1),
        np.abs(d2).max(1),
        np.abs(m2 - m1),
        np.abs(s2 - s1),
        r2 - r1,
        np.abs(v - med[:, None]).max(1),
        (np.abs(v - mu[:, None]) > 2.5 * sd[:, None]).sum(1).astype(np.float64),
        v.max(1) - v.min(1),
        np.abs(d1).mean(1) / sd,
    ]
    return np.stack(F, axis=1)


def main():
    json.load(open(sys.argv[1]))  # card read for contract compliance
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(X)
    nf = F.shape[1]
    mu, sd = F.mean(0), F.std(0); sd[sd < 1e-9] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n = Z.shape[0]
    npos = max(1, int((y == 1).sum())); nneg = n - npos
    wpos = min(10.0, nneg / npos)
    sw = np.where(y == 1, wpos, 1.0).astype(np.float32)
    rng = np.random.default_rng(SEED)
    w = np.zeros(nf, np.float32); b = np.zeros(1, np.float32)
    mw = np.zeros(nf, np.float32); vw = np.zeros(nf, np.float32)
    mb = np.zeros(1, np.float32); vb = np.zeros(1, np.float32)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, ww = Z[idx], y[idx], sw[idx]
            logit = z @ w + b
            # sigmoid
            p = 1.0 / (1.0 + np.exp(-logit))
            g = (p - yy) * ww
            gsum = g.sum()
            gw = (z.T @ g) / gsum + L2 * w
            gb = np.array([gsum / gsum])
            t += 1
            mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = (struct.pack("<2i", 0x414E4631, nf)
           + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
           + w.astype("<f4").tobytes() + b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anomalyfeat: ./infer weights.bin in.rec N
 * Reads weights (magic 0x414E4631, nf, mu[nf], sd[nf], w[nf], b), computes the same
 * window statistics in double precision, standardized, single logit; class = logit > 0.
 * Output: one record per input, one byte (the class). */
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

#define D 64
#define NF 12

static void sort64(double *a) { /* insertion sort for median */
    for (int i = 1; i < D; i++) { double x = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > x) { a[j + 1] = a[j]; j--; } a[j + 1] = x; }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x31 || wb[1] != 0x46 || wb[2] != 0x4E || wb[3] != 0x41) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    if (nf != NF || nw != 8 + 12L * nf + 4) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + nf, *w = sd + nf;
    float bias; memcpy(&bias, sd + 2 * nf, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double v[D], d1[D - 1], d2[D - 2], med_buf[D];
        double m1 = 0, m2 = 0, s1 = 0, s2 = 0, mean = 0, m2t = 0;
        for (int j = 0; j < D; j++) {
            v[j] = (double)xi[j] * (8.0 / 255.0) - 4.0;
            mean += v[j]; m2t += v[j] * v[j];
            if (j < 32) { m1 += v[j]; s1 += v[j] * v[j]; } else { m2 += v[j]; s2 += v[j] * v[j]; }
        }
        mean /= D; double var = m2t / D - mean * mean; if (var < 0) var = 0;
        double sdv = var > 1e-18 ? sqrt(var) : 0;
        m1 /= 32; m2 /= 32; s1 = s1 / 32 - m1 * m1; if (s1 < 0) s1 = 0;
        s2 = s2 / 32 - m2 * m2; if (s2 < 0) s2 = 0;
        double sd1 = sqrt(s1), sd2 = sqrt(s2);
        for (int j = 0; j < D - 1; j++) d1[j] = v[j + 1] - v[j];
        for (int j = 0; j < D - 2; j++) d2[j] = d1[j + 1] - d1[j];
        double ad1 = 0, ad1a = 0, ad1b = 0, md1 = 0, md2 = 0, rng = v[0], vmin = v[0], vmax = v[0];
        for (int j = 0; j < D - 1; j++) {
            double a = fabs(d1[j]); ad1 += a; if (a > md1) md1 = a;
            if (j < 31) ad1a += a; else ad1b += a;
        }
        ad1a /= 31; ad1b /= 32; ad1 /= D - 1;
        for (int j = 0; j < D - 2; j++) { double a = fabs(d2[j]); if (a > md2) md2 = a; }
        for (int j = 0; j < D; j++) {
            if (v[j] < vmin) vmin = v[j]; if (v[j] > vmax) vmax = v[j];
            med_buf[j] = v[j];
        }
        sort64(med_buf);
        double med = 0.5 * (med_buf[31] + med_buf[32]);
        double mres = 0, spikes = 0;
        for (int j = 0; j < D; j++) {
            double a = fabs(v[j] - med); if (a > mres) mres = a;
            if (fabs(v[j] - mean) > 2.5 * (sdv + 1e-9)) spikes += 1;
        }
        double f[NF] = {
            mean, sdv, ad1, md1, md2, fabs(m2 - m1), fabs(sd2 - sd1), ad1b - ad1a,
            mres, spikes, vmax - vmin, ad1 / (sdv + 1e-3)
        };
        double logit = (double)bias;
        for (int j = 0; j < NF; j++)
            logit += (double)w[j] * ((f[j] - (double)mu[j]) / (double)sd[j]);
        unsigned char cls = logit > 0.0 ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```