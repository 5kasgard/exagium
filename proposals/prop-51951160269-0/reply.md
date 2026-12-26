```hypothesis
Family: label-sigstat — an interpretable anomaly-feature logistic model. Instead of learning byte lookup
tables, train.py converts each 64-byte window back to signal values and extracts 10 robust statistics that
directly match the three injected anomaly types: max robust z-score (spike / level shift), best-split mean
difference normalized by MAD (level shift), max one-sided curvature residual (spike), log energy ratios of
first/second differences between window halves and total high-frequency energy (frequency change), plus
range/MAD and mean |d1|, |d2|. A small L2-regularized softmax (Adam, fixed seed) on these z-scored features
should beat table-linear, whose per-byte tables cannot express comparisons across time positions (spikes,
shifts, frequency ratios are relational). Failure mode: if the dev accuracy does not exceed label-linear's
or cost per item is not comparable (feature extraction is O(64 log 64) sort), the relational hypothesis is
wrong. Hyperparameters are fixed (no tuning split used), training is deterministic, weights are a small
float blob; infer.c recomputes the identical features in double precision and does one dot product.
```

```python
"""label-sigstat: robust signal-statistics + softmax logistic for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Weights: int32 magic 0x53544131, int32 nfeat, int32 C; float32 mu[nfeat], inv_sd[nfeat],
W[nfeat][C], b[C]. infer.c recomputes the same features in double precision."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NF = 10
MAGIC = 0x53544131


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    """X: (n,64) uint8 -> (n,10) float64. Must mirror infer.c exactly."""
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = v.shape[0]
    med = np.median(v, axis=1, keepdims=True)
    mad = np.median(np.abs(v - med), axis=1)
    mad = np.where(mad < 1e-9, 1e-9, mad)[:, None]
    zmax = np.abs(v - med).max(axis=1) / mad[:, 0]
    tri = v[:, 1:-1] - 0.5 * (v[:, :-2] + v[:, 2:])
    spike = np.abs(tri).max(axis=1) / mad[:, 0]
    csum = np.concatenate([np.zeros((n, 1)), np.cumsum(v, axis=1)], axis=1)
    tot = csum[:, -1:]
    idx = np.arange(8, 57)
    left = csum[:, idx] / idx[None, :]
    right = (tot - csum[:, idx]) / (64 - idx)[None, :]
    shift = np.abs(left - right).max(axis=1) / mad[:, 0]
    d1 = v[:, 1:] - v[:, :-1]                      # 63 values
    d2 = v[:, 2:] - 2.0 * v[:, 1:-1] + v[:, :-2]   # 62 values
    m1 = np.abs(d1).mean(axis=1)
    m2 = np.abs(d2).mean(axis=1)
    a1 = np.abs(d1[:, :32]).mean(axis=1)
    b1 = np.abs(d1[:, 32:]).mean(axis=1)
    r1 = np.log((b1 + 1e-6) / (a1 + 1e-6))
    a2 = np.abs(d2[:, :31]).mean(axis=1)
    b2 = np.abs(d2[:, 31:]).mean(axis=1)
    r2 = np.log((b2 + 1e-6) / (a2 + 1e-6))
    p1 = (d1[:, :32] ** 2).sum(axis=1)
    p2 = (d1[:, 32:] ** 2).sum(axis=1)
    rng = (v.max(axis=1) - v.min(axis=1)) / mad[:, 0]
    F = np.stack([zmax, spike, shift, r1, r2, m1 / mad[:, 0], m2 / mad[:, 0], rng,
                  p1 / (mad[:, 0] ** 2), p2 / (mad[:, 0] ** 2)], axis=1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    recs = records(sys.argv[2])
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d)
    keys = records(sys.argv[3])
    y = np.array([r[0] for r in keys], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    if n:
        F = features(X)
        mu = F.mean(axis=0)
        sd = F.std(axis=0)
        sd = np.where(sd < 1e-9, 1.0, sd)
        Z = ((F - mu) / sd).astype(np.float64)
        W = np.zeros((NF, C))
        b = np.zeros(C)
        mW = np.zeros_like(W); vW = np.zeros_like(W)
        mb = np.zeros_like(b); vb = np.zeros_like(b)
        t = 0
        for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
            order = rng.permutation(n)
            for s in range(0, n, BATCH):
                idx = order[s:s + BATCH]
                zb, yy = Z[idx], y[idx]
                S = zb @ W + b
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                G = (P / len(yy))
                gW = zb.T @ G + L2 * W
                gb = G.sum(axis=0)
                t += 1
                for p, g, m, vv in ((W, gW, mW, vW), (b, gb, mb, vb)):
                    m *= 0.9; m += 0.1 * g
                    vv *= 0.999; vv += 0.001 * g * g
                    p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    else:
        mu = np.zeros(NF); sd = np.ones(NF)
        W = np.zeros((NF, C)); b = np.zeros(C)
    out = struct.pack("<3i", MAGIC, NF, C)
    out += mu.astype("<f4").tobytes()
    out += (1.0 / sd).astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigstat: ./infer weights.bin in.rec N
 * Recomputes the 10 robust signal features (mirroring train.py in double precision) and applies a
 * linear softmax. Weights: int32 magic 0x53544131, nfeat, C; float32 mu[nf], inv_sd[nf], W[nf][C], b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define NF 10
#define MAGIC 0x53544131

static int dcmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median64(double *s, int n) { /* n even; average the two middle order statistics */
    qsort(s, n, sizeof(double), dcmp);
    return 0.5 * (s[n / 2 - 1] + s[n / 2]);
}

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

static void features(const unsigned char *xb, int d, double *f) {
    double v[64], s[64], e[64];
    for (int i = 0; i < d; i++) v[i] = (double)xb[i] * (8.0 / 255.0) - 4.0;
    memcpy(s, v, sizeof(double) * d);
    double med = median64(s, d);
    for (int i = 0; i < d; i++) e[i] = fabs(v[i] - med);
    memcpy(s, e, sizeof(double) * d);
    double mad = median64(s, d);
    if (mad < 1e-9) mad = 1e-9;
    double zmax = 0.0, spike = 0.0, shift = 0.0, mn = v[0], mx = v[0];
    for (int i = 0; i < d; i++) {
        double a = fabs(v[i] - med) / mad;
        if (a > zmax) zmax = a;
        if (v[i] < mn) mn = v[i];
        if (v[i] > mx) mx = v[i];
    }
    for (int t = 1; t + 1 < d; t++) {
        double a = fabs(v[t] - 0.5 * (v[t - 1] + v[t + 1])) / mad;
        if (a > spike) spike = a;
    }
    double tot = 0.0, c = 0.0;
    for (int i = 0; i < d; i++) tot += v[i];
    for (int t = 8; t <= 56; t++) {
        double cl = 0.0;
        for (int i = 0; i < t; i++) cl += v[i];
        double left = cl / t, right = (tot - cl) / (d - t);
        double a = fabs(left - right) / mad;
        if (a > shift) shift = a;
        (void)c;
    }
    double d1[63], d2[62];
    int nd1 = d - 1, nd2 = d - 2;
    for (int t = 0; t < nd1; t++) d1[t] = v[t + 1] - v[t];
    for (int t = 0; t < nd2; t++) d2[t] = v[t + 2] - 2.0 * v[t + 1] + v[t];
    double m1 = 0, m2 = 0, a1 = 0, b1 = 0, a2 = 0, b2 = 0, p1 = 0, p2 = 0;
    for (int t = 0; t < nd1; t++) {
        m1 += fabs(d1[t]);
        if (t < 32) { a1 += fabs(d1[t]); p1 += d1[t] * d1[t]; }
        else { b1 += fabs(d1[t]); p2 += d1[t] * d1[t]; }
    }
    m1 /= nd1; a1 /= 32.0; b1 /= (double)(nd1 - 32);
    for (int t = 0; t < nd2; t++) {
        m2 += fabs(d2[t]);
        if (t < 31) a2 += fabs(d2[t]); else b2 += fabs(d2[t]);
    }
    m2 /= nd2; a2 /= 31.0; b2 /= (double)(nd2 - 31);
    f[0] = zmax;
    f[1] = spike;
    f[2] = shift;
    f[3] = log((b1 + 1e-6) / (a1 + 1e-6));
    f[4] = log((b2 + 1e-6) / (a2 + 1e-6));
    f[5] = m1 / mad;
    f[6] = m2 / mad;
    f[7] = (mx - mn) / mad;
    f[8] = p1 / (mad * mad);
    f[9] = p2 / (mad * mad);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || *(int32_t *)wb != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf = *(int32_t *)(wb + 4), C = *(int32_t *)(wb + 8);
    if (nf != NF || C < 1 || C > 256) { fprintf(stderr, "bad weights header\n"); return 3; }
    if (nw != 12 + 4L * (2L * nf + (long)nf * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12);
    const float *isd = mu + nf;
    const float *W = isd + nf;
    const float *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best = 0;
    double f[NF], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        features(xi, (int)k, f);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < NF; j++) s += (double)W[(long)j * C + c] * ((f[j] - (double)mu[j]) * (double)isd[j]);
            sc[c] = s;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```