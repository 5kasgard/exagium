```hypothesis
Family: label-fstats — a fixed, hand-designed statistical feature extractor for the 64-byte window (mean, std, max/mean absolute first and second differences, half-window mean shift and stds, lag-1 difference autocorrelation, moving-average residual max/RMS, tail-vs-head trend, range), followed by a balanced multinomial logistic model trained in Python.
Why: the three anomaly types are exactly what these features expose — a +-8 sd spike dominates the second differences and moving-average residual, a +6 sd level shift dominates the half-window mean difference, and a frequency change breaks smoothness (elevated d2/residual energy). A 14-feature linear model should separate the classes far better than 16k free per-byte-table parameters (label-linear), at ~64 cheap adds per item.
Evidence against: if dev accuracy of fstats does not beat label-linear (or tuned tuning-split accuracy is at the 0.895 majority floor), the anomalies are not captured by window statistics and the family fails.
```

```python
"""label-fstats: hand-crafted window statistics + balanced logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Weights format: int32 magic 0x31545346, int32 NF, int32 C, then float32 mu[NF], sd[NF],
W[C][NF], b[C]. All model math float32 on disk; features are computed in double in both
train.py and infer.c with the same operation order."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, EPOCHS, BATCH = 1, 0.05, 1e-4, 300, 128
NF = 14
MAGIC = 0x31545346


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n, d) uint8; decoded x = b*8/255 - 4 (inverse of (x+4)/8*255)
    n, d = X.shape
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(x, axis=1)                      # (n, d-1)
    d2 = np.diff(d1, axis=1)                     # (n, d-2)
    a1, a2 = np.abs(d1), np.abs(d2)
    h = d // 2
    # 5-tap moving average residual, interior points only (i = 2..d-3), like infer.c
    c = np.cumsum(np.concatenate([np.zeros((n, 1)), x], axis=1), axis=1)
    ma = (c[:, 5:] - c[:, :-5]) / 5.0            # (n, d-4) == mean of x[i-2..i+2]
    res = np.abs(x[:, 2:d - 2] - ma)
    F = np.empty((n, NF), dtype=np.float64)
    F[:, 0] = x.mean(axis=1)
    F[:, 1] = x.std(axis=1)
    F[:, 2] = a1.max(axis=1)
    F[:, 3] = a1.mean(axis=1)
    F[:, 4] = a2.max(axis=1)
    F[:, 5] = a2.mean(axis=1)
    F[:, 6] = x[:, h:].mean(axis=1) - x[:, :h].mean(axis=1)
    F[:, 7] = x[:, :h].std(axis=1)
    F[:, 8] = x[:, h:].std(axis=1)
    F[:, 9] = (d1[:, :-1] * d1[:, 1:]).mean(axis=1)
    F[:, 10] = res.max(axis=1)
    F[:, 11] = np.sqrt((res * res).mean(axis=1))
    F[:, 12] = x[:, -8:].mean(axis=1) - x[:, :8].mean(axis=1)
    F[:, 13] = x.max(axis=1) - x.min(axis=1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    F = features(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0.0] = 1.0
    Z = (F - mu) / sd
    # balanced class weights
    cw = np.empty(C)
    for c in range(C):
        cnt = max(1, int((y == c).sum()))
        cw[c] = n / (C * cnt)
    w = cw[y]

    rng = np.random.default_rng(SEED)
    Wm = np.zeros((C, NF), dtype=np.float64)
    bm = np.zeros(C, dtype=np.float64)
    mW = np.zeros_like(Wm); vW = np.zeros_like(Wm)
    mb = np.zeros_like(bm); vb = np.zeros_like(bm)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            zb, yy, ww = Z[idx], y[idx], w[idx]
            S = zb @ Wm.T + bm
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            G = P.copy()
            G[np.arange(len(yy)), yy] -= 1.0
            G *= ww[:, None]
            G /= ww.sum()
            gW = G.T @ zb + L2 * Wm
            gb = G.sum(axis=0)
            t += 1
            for arr, g, m, v in ((Wm, gW, mW, vW), (bm, gb, mb, vb)):
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                arr -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<3i", MAGIC, NF, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += Wm.astype("<f4").tobytes()
    out += bm.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fstats: ./infer weights.bin in.rec N
 * Reads weights.bin (magic 0x31545346, NF=14 features, C classes), computes the same
 * double-precision window statistics as train.py for each record, standardizes with the
 * stored mu/sd, and writes the argmax class byte (first max wins) per record. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 14
#define MAGIC 0x31545346

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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

/* same formulas and order as train.py features(); d >= 8 required */
static void feats(const unsigned char *b, int d, double *f) {
    double *x = malloc(sizeof(double) * d);
    double *d1 = malloc(sizeof(double) * (d > 1 ? d - 1 : 1));
    double *d2 = malloc(sizeof(double) * (d > 2 ? d - 2 : 1));
    if (!x || !d1 || !d2) { fprintf(stderr, "oom\n"); exit(3); }
    int i;
    double s = 0.0, sq = 0.0;
    for (i = 0; i < d; i++) { x[i] = (double)b[i] * (8.0 / 255.0) - 4.0; s += x[i]; }
    double mean = s / d;
    for (i = 0; i < d; i++) { double e = x[i] - mean; sq += e * e; }
    for (i = 0; i < d - 1; i++) d1[i] = x[i + 1] - x[i];
    for (i = 0; i < d - 2; i++) d2[i] = d1[i + 1] - d1[i];
    double m1 = 0.0, m2 = 0.0, mx1 = 0.0, mx2 = 0.0, sa = 0.0, corr = 0.0;
    for (i = 0; i < d - 1; i++) { double a = d1[i] < 0 ? -d1[i] : d1[i]; sa += a; if (a > mx1) mx1 = a; }
    for (i = 0; i < d - 2; i++) { double a = d2[i] < 0 ? -d2[i] : d2[i]; m2 += a; if (a > mx2) mx2 = a; }
    int h = d / 2, sh = 0.0, dummy = 0; (void)dummy;
    double sf = 0.0, ss = 0.0, sqf = 0.0, sqs = 0.0;
    for (i = 0; i < h; i++) { sf += x[i]; sqf += x[i] * x[i]; }
    for (i = h; i < d; i++) { ss += x[i]; sqs += x[i] * x[i]; }
    for (i = 0; i < d - 2; i++) corr += d1[i] * d1[i + 1];
    /* moving-average residual over i = 2..d-3, window 5 */
    double rmax = 0.0, rsq = 0.0; int rc = d - 4;
    for (i = 2; i <= d - 3; i++) {
        double ma = (x[i - 2] + x[i - 1] + x[i] + x[i + 1] + x[i + 2]) / 5.0;
        double r = x[i] - ma; if (r < 0) r = -r;
        if (r > rmax) rmax = r;
        rsq += r * r;
    }
    double t8 = 0.0, h8 = 0.0, mn = x[0], mx = x[0];
    for (i = 0; i < 8; i++) h8 += x[i];
    for (i = d - 8; i < d; i++) t8 += x[i];
    for (i = 0; i < d; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    double var = sq / d;
    double varf = sqf / h - (sf / h) * (sf / h);
    double vars = sqs / (d - h) - (ss / (d - h)) * (ss / (d - h));
    f[0] = mean;
    f[1] = var > 0 ? sqrt(var) : 0.0;
    f[2] = mx1;
    f[3] = sa / (d - 1);
    f[4] = mx2;
    f[5] = m2 / (d - 2);
    f[6] = ss / (d - h) - sf / h;
    f[7] = varf > 0 ? sqrt(varf) : 0.0;
    f[8] = vars > 0 ? sqrt(vars) : 0.0;
    f[9] = corr / (d - 2);
    f[10] = rmax;
    f[11] = rc > 0 ? sqrt(rsq / rc) : 0.0;
    f[12] = t8 / 8.0 - h8 / 8.0;
    f[13] = mx - mn;
    free(x); free(d1); free(d2);
    (void)sh; (void)m1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    if (N < 0) { fprintf(stderr, "bad N\n"); return 2; }
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t magic, nf, C;
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (magic != MAGIC || nf != NF || C < 2 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    long expect = 12 + 4L * (2L * NF + (long)C * (NF + 1));
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12);
    const float *sd = mu + NF;
    const float *W = sd + NF;
    const float *bb = W + (long)C * NF;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * NF);
    double *sc = malloc(sizeof(double) * C);
    if (!f || !sc) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < 8) { fprintf(stderr, "item %ld too short (%u bytes)\n", i, k); return 3; }
        feats(xi, (int)k, f);
        for (int c = 0; c < C; c++) {
            double z = bb[c];
            for (int j = 0; j < NF; j++) {
                double s = sd[j] != 0.0f ? (double)sd[j] : 1.0;
                z += (double)W[(long)c * NF + j] * ((f[j] - (double)mu[j]) / s);
            }
            sc[c] = z;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```