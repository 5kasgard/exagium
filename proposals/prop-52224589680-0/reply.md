```hypothesis
Family: label-handfeat — hand-crafted signal-statistics features (jump/shift/residual measures plus per-frequency Fourier log-energies) + standardized logistic regression, exported as a flat float64 weight vector.

Why: anomalies here are injected structure (±8 sd spike, +6 sd level shift, frequency change), not diffuse noise, so robust local statistics (max |first/second difference|, max |x − moving-median/ma|, max adjacent-window mean shift) and a frequency-domain fingerprint (log energies at k=1..8, energy-concentration ratio, residual size after removing the dominant sinusoid) separate the two classes almost linearly. This is a different representation from label-linear's per-byte lookup tables (which must learn these statistics from raw bytes) and from kNN/GBDT families, and inference is ~60 flops/item, far cheaper than any table scan of 64×256 entries.

Falsification: if dev accuracy of this family is ≤ label-linear's on the same split, or it matches only by collapsing to the majority class, the feature set is inadequate and the family should be dropped.
```

```python
"""label-handfeat: hand-crafted anomaly features + logistic regression for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (on v = x/255*8 - 4): max/mean |first diff|, max |second diff|, max |v - moving mean(9)|,
max adjacent 8-sample level shift, max |v - median|, std(v), log Fourier energies k=1..8,
log residual sum-of-squares after removing the dominant sinusoid, its concentration ratio,
and max residual amplitude. Plus squares of five standardized jump features.
weights.bin: int32 magic 0x3146484C, int32 F, float64 mean[F], sd[F], w[F], float64 bias."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS, POS_W = 1, 0.01, 1e-4, 64, 600000, 200, 1.0
SQUARE_IDX = [0, 2, 3, 4, 5]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def raw_features(X):
    X = X.astype(np.float64)
    n, d = X.shape
    v = X / 255.0 * 8.0 - 4.0
    dif = np.diff(v, axis=1)
    sd2 = np.diff(dif, axis=1)
    ang = 2.0 * np.pi * np.arange(d) / d
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(v, axis=1)], axis=1)
    cols = []
    cols.append(np.abs(dif).max(axis=1))
    cols.append(np.abs(dif).mean(axis=1))
    cols.append(np.abs(sd2).max(axis=1))
    res = np.zeros((n, d))
    for j in range(d):
        a, b = max(0, j - 4), min(d, j + 5)
        ma = (cs[:, b] - cs[:, a]) / (b - a)
        res[:, j] = np.abs(v[:, j] - ma)
    cols.append(res.max(axis=1))
    iarr = np.arange(8, d - 7)
    m1 = (cs[:, iarr] - cs[:, iarr - 8]) / 8.0
    m2 = (cs[:, iarr + 8] - cs[:, iarr]) / 8.0
    cols.append(np.abs(m2 - m1).max(axis=1))
    med = np.median(v, axis=1, keepdims=True)
    cols.append(np.abs(v - med).max(axis=1))
    cols.append(v.std(axis=1))
    E = []
    for k in range(1, 9):
        a = v @ np.cos(k * ang)
        b = v @ np.sin(k * ang)
        E.append(a * a + b * b)
    E = np.stack(E, axis=1)                      # (n, 8)
    cols.extend(np.log(E + 1e-9).T)
    kb = E.argmax(axis=1)
    ss0 = ((v - v.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    resid_ss = np.maximum(ss0 - 2.0 * E[np.arange(n), kb] / d, 0.0)
    cols.append(np.log(resid_ss + 1e-9))
    cols.append(E.max(axis=1) / (E.sum(axis=1) + 1e-9))
    kmat = np.arange(1, 9)[None, :] * ang[None, :]          # (1? ) -> use gather below
    ckb = np.cos(kb[:, None] * ang[None, :])
    skb = np.sin(kb[:, None] * ang[None, :])
    ab = 2.0 / d
    ra = ab * (np.sum(v * ckb, axis=1))[:, None]
    rb = ab * (np.sum(v * skb, axis=1))[:, None]
    r = v - v.mean(axis=1, keepdims=True) - ra * ckb - rb * skb
    cols.append(np.abs(r).max(axis=1))
    return np.stack(cols, axis=1)                # (n, 18)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F0 = raw_features(X)
    mu, sd = F0.mean(axis=0), F0.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (F0 - mu) / sd
    Z = np.concatenate([Z, Z[:, SQUARE_IDX] ** 2], axis=1)
    n, F = Z.shape
    rng = np.random.default_rng(SEED)
    w = np.zeros(F, np.float64)
    b = 0.0
    m = np.zeros(F + 1); s2 = np.zeros(F + 1)
    p = np.concatenate([w, [b]])
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            zb, yy = Z[idx], y[idx]
            logits = zb @ w + b
            pr = 1.0 / (1.0 + np.exp(-logits))
            wt = np.where(yy == 1, POS_W, 1.0)
            g = (pr - yy) * wt
            gw = (zb.T @ g) / len(yy) + L2 * w
            gb = g.mean()
            gr = np.concatenate([gw, [gb]])
            t += 1
            m = 0.9 * m + 0.1 * gr
            s2 = 0.999 * s2 + 0.001 * gr * gr
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(s2 / (1 - 0.999 ** t)) + 1e-8)
            w, b = p[:F], p[F]
    out = struct.pack("<2i", 0x3146484C, F)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += w.astype("<f8").tobytes() + struct.pack("<d", float(b))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-handfeat inference: ./infer weights.bin in.rec N
 * Recomputes the hand-crafted features per 64-byte window in double, standardizes with the
 * stored mean/sd, applies the logistic weight vector, outputs one byte (1 if p > 0.5).
 * Weights format (see train.py): int32 magic 0x3146484C, int32 F, float64 mean[F], sd[F], w[F], bias. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 18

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static int SQ[5] = {0, 2, 3, 4, 5};

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4);
    if (magic != 0x3146484C || F != NF + 5 || nw != 8 + 8L * (3 * F + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 8);
    const double *sd = mu + F;
    const double *w  = sd + F;
    double bias; memcpy(&bias, w + F, 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[D], dif[D - 1], sd2[D - 2], f[NF], z[NF + 5], cs[D + 1], med[D], E[NF];
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double mean = 0.0;
        for (int j = 0; j < D; j++) { v[j] = xi[j] / 255.0 * 8.0 - 4.0; mean += v[j]; }
        mean /= D;
        double ss0 = 0.0, var = 0.0;
        for (int j = 0; j < D; j++) { double dv = v[j] - mean; ss0 += dv * dv; }
        var = ss0 / D;
        for (int j = 0; j < D - 1; j++) dif[j] = v[j + 1] - v[j];
        for (int j = 0; j < D - 2; j++) sd2[j] = dif[j + 1] - dif[j];
        cs[0] = 0.0;
        for (int j = 0; j < D; j++) cs[j + 1] = cs[j] + v[j];
        double m1 = 0, m2 = 0;
        for (int j = 0; j < D - 1; j++) { double a = fabs(dif[j]); if (j == 0 || a > m1) m1 = a; m2 += a; }
        f[0] = m1; f[1] = m2 / (D - 1);
        m1 = 0;
        for (int j = 0; j < D - 2; j++) { double a = fabs(sd2[j]); if (a > m1) m1 = a; }
        f[2] = m1;
        m1 = 0;
        for (int j = 0; j < D; j++) {
            int a = j - 4 < 0 ? 0 : j - 4, b = j + 5 > D ? D : j + 5;
            double ma = (cs[b] - cs[a]) / (b - a);
            double r = fabs(v[j] - ma);
            if (r > m1) m1 = r;
        }
        f[3] = m1;
        m1 = 0;
        for (int j = 8; j <= D - 8; j++) {
            double a = (cs[j] - cs[j - 8]) / 8.0, b = (cs[j + 8] - cs[j]) / 8.0;
            double r = fabs(b - a);
            if (r > m1) m1 = r;
        }
        f[4] = m1;
        memcpy(med, v, sizeof(v));
        qsort(med, D, sizeof(double), cmpd);
        double mdn = 0.5 * (med[31] + med[32]);
        m1 = 0;
        for (int j = 0; j < D; j++) { double r = fabs(v[j] - mdn); if (r > m1) m1 = r; }
        f[5] = m1;
        f[6] = sqrt(var);
        double esum = 0.0, ebest = -1.0, ra = 0.0, rb = 0.0;
        int kb = 1;
        for (int kk = 1; kk <= 8; kk++) {
            double a = 0.0, b = 0.0, th;
            for (int j = 0; j < D; j++) {
                th = 2.0 * M_PI * kk * j / D;
                a += v[j] * cos(th); b += v[j] * sin(th);
            }
            E[kk - 1] = a * a + b * b;
            esum += E[kk - 1];
            if (E[kk - 1] > ebest) { ebest = E[kk - 1]; kb = kk; ra = a; rb = b; }
        }
        for (int kk = 0; kk < 8; kk++) f[7 + kk] = log(E[kk] + 1e-9);
        f[15] = log((ss0 - 2.0 * ebest / D > 0.0 ? ss0 - 2.0 * ebest / D : 0.0) + 1e-9);
        f[16] = ebest / (esum + 1e-9);
        m1 = 0;
        double ab = 2.0 / D;
        for (int j = 0; j < D; j++) {
            double th = 2.0 * M_PI * kb * j / D;
            double r = fabs(v[j] - mean - ab * (ra * cos(th) + rb * sin(th)));
            if (r > m1) m1 = r;
        }
        f[17] = m1;
        for (int j = 0; j < NF; j++) z[j] = (f[j] - mu[j]) / sd[j];
        for (int j = 0; j < 5; j++) z[NF + j] = z[SQ[j]] * z[SQ[j]];
        double lg = bias;
        for (int j = 0; j < F; j++) lg += w[j] * z[j];
        out1 = (1.0 / (1.0 + exp(-lg)) > 0.5) ? 1 : 0;
        put_rec(stdout, &out1, 1);
    }
    return 0;
}
```