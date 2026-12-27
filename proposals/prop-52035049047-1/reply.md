```hypothesis
Family: label-specfeat — a small handcrafted "residual + spectral" feature extractor feeding a logistic
classifier with a train-tuned decision threshold. Features (all O(d) or O(d^2), d=64): robust-scaled max and
second max second-difference (spikes), split-half second-difference energy log-ratio and split-half mean shift
(level shifts), max deviation from a 9-tap moving average, max z-score, endpoint jumps, and Goertzel powers at
12 frequencies computed separately on each half (frequency changes show up as half-to-half power ratios and
dominant-frequency moves). A pure sinusoid in noise makes all these statistics tightly concentrated for normal
windows, so a linear boundary on ~11 standardized ratios should separate the three injected anomaly types far
better than a 64-input linear table, at a few thousand simple ops per item (no trig in the hot loop: Goertzel
recursions need 12 cos calls per item). It should beat label-linear on dev accuracy at comparable or lower
cost. If dev accuracy is at or below label-linear's ~0.96, the spectral half-window features are not
capturing the frequency-change anomaly and the family fails.
```

```python
"""label-specfeat: residual + Goertzel spectral statistics -> threshold-tuned logistic.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 7, single thread)
Features per 64-byte window (float64 in both train and infer):
 0: max |second difference| / median|second difference|
 1: second max |second difference| (excluding +-2 around the first max) / same scale
 2: log(mean d2^2 second half / mean d2^2 first half)
 3: max split-point |mean right - mean left| / sd(x)
 4: max |x - 9-tap moving average| / median|d2|
 5: max |x - mean| / sd
 6: max endpoint jump / median|d2|
 7: max over k=2..12 of Goertzel power ratio (second half / first half)
 8: argmax k of that ratio
 9: argmax_k P1 - argmax_k P2 (dominant frequency shift)
10: power ratio at the first-half dominant frequency
Logistic regression (Adam, minibatch 128), then the decision threshold is tuned on train accuracy and
folded into the bias. Weights: int32 magic 0x414E4631, int32 nf=11, float32 mean[nf], sd[nf], w[nf], b."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS, NF = 7, 0.05, 1e-4, 128, 300, 11
MAGIC = 0x414E4631


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    n = x.shape[0]
    d2 = (x[:, 2:] - 2.0 * x[:, 1:-1]) + x[:, :-2]
    ad = np.abs(d2)
    adsr = np.sort(ad, axis=1)
    s = (adsr[:, 30] + adsr[:, 31]) / 2.0 + 1e-6
    mu = x.mean(1)
    sd = x.std(1) + 1e-6
    F = np.empty((n, NF))
    F[:, 0] = ad.max(1) / s
    am = ad.argmax(1)
    idx = np.arange(62)[None, :]
    adx = np.where(np.abs(idx - am[:, None]) <= 2, -1.0, ad)
    F[:, 1] = adx.max(1) / s
    m1 = (d2[:, :31] ** 2).mean(1)
    m2 = (d2[:, 31:] ** 2).mean(1)
    F[:, 2] = np.log((m2 + 1e-12) / (m1 + 1e-12))
    cs = np.cumsum(x, axis=1)
    tot = cs[:, 63]
    t = np.arange(1, 64)
    left = cs[:, t - 1] / t
    right = (tot[:, None] - cs[:, t - 1]) / (64 - t)
    F[:, 3] = np.abs(right - left).max(1) / sd
    ma = (cs[:, 8:] - np.concatenate([np.zeros((n, 1)), cs[:, :55]], axis=1)) / 9.0
    F[:, 4] = np.abs(x[:, 4:60] - ma).max(1) / s
    F[:, 5] = (np.abs(x - mu[:, None]) / sd[:, None]).max(1)
    F[:, 6] = np.maximum(np.abs(x[:, 0] - x[:, 1]), np.abs(x[:, 63] - x[:, 62])) / s
    P1 = np.empty((n, 12)); P2 = np.empty((n, 12))
    for k in range(1, 13):
        q = 2.0 * np.cos(np.pi * k / 32.0)
        s1 = np.zeros(n); s2 = np.zeros(n)
        for j in range(32):
            s0 = x[:, j] + q * s1 - s2; s2 = s1; s1 = s0
        P1[:, k - 1] = s1 * s1 + s2 * s2 - q * s1 * s2
        s1 = np.zeros(n); s2 = np.zeros(n)
        for j in range(32, 64):
            s0 = x[:, j] + q * s1 - s2; s2 = s1; s1 = s0
        P2[:, k - 1] = s1 * s1 + s2 * s2 - q * s1 * s2
    r = (P2 + 1e-12) / (P1 + 1e-12)
    F[:, 7] = r[:, 1:].max(1)
    F[:, 8] = r[:, 1:].argmax(1) + 2.0
    F[:, 9] = (P1.argmax(1) - P2.argmax(1)).astype(np.float64)
    F[:, 10] = r[np.arange(n), P1.argmax(1)]
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(X)
    m, sdv = F.mean(0), F.std(0) + 1e-9
    Z = (F - m) / sdv
    n = len(y)
    rng = np.random.default_rng(SEED)
    w = np.zeros(NF); b = 0.0
    mw = np.zeros(NF); vw = np.zeros(NF); mb = vb = 0.0
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            ix = order[st:st + BATCH]
            z, yy = Z[ix], y[ix]
            p = 1.0 / (1.0 + np.exp(-(z @ w + b)))
            g = p - yy
            gw = z.T @ g / len(ix) + L2 * w
            gb = np.array(g.mean())
            t += 1
            mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (math.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    sc = Z @ w + b
    cand = np.unique(sc)
    thrs = np.concatenate([[-1e18], (cand[:-1] + cand[1:]) / 2.0, [cand[-1] + 1.0]])
    best_acc, best_tau = -1.0, float(thrs[0])
    for tau in thrs:
        acc = ((sc >= tau).astype(np.int64) == y).mean()
        if acc > best_acc + 1e-15:
            best_acc, best_tau = acc, float(tau)
    b2 = b - best_tau
    out = struct.pack("<2i", MAGIC, NF)
    out += m.astype("<f4").tobytes() + sdv.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + np.array([b2], np.float64).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-specfeat inference: ./infer weights.bin in.rec N
 * Recomputes the 11 residual/spectral features per 64-byte window in float64 (matching train.py's
 * operation order), standardizes with the stored means/sds, and thresholds the linear score.
 * Weights: int32 magic 0x414E4631, int32 nf, float32 mean[nf], sd[nf], w[nf], b. Output: one byte 0/1. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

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

static void feats(const unsigned char *bb, const double *mu_a, const double *sd_a, const double *w,
                  double b, int nf, unsigned char *out) {
    double x[64];
    for (int i = 0; i < 64; i++) x[i] = bb[i] * 8.0 / 255.0 - 4.0;
    double d2[62], ad[62], ads[62];
    for (int j = 0; j < 62; j++) {
        d2[j] = (x[j + 2] - 2.0 * x[j + 1]) + x[j];
        ad[j] = fabs(d2[j]); ads[j] = ad[j];
    }
    for (int i = 1; i < 62; i++) {
        double v = ads[i]; int j = i - 1;
        while (j >= 0 && ads[j] > v) { ads[j + 1] = ads[j]; j--; }
        ads[j + 1] = v;
    }
    double s = (ads[30] + ads[31]) / 2.0 + 1e-6;
    double mu = 0.0;
    for (int i = 0; i < 64; i++) mu += x[i];
    mu /= 64.0;
    double vsum = 0.0;
    for (int i = 0; i < 64; i++) { double dv = x[i] - mu; vsum += dv * dv; }
    double sd = sqrt(vsum / 64.0) + 1e-6;
    double F[64];
    double amx = ad[0]; int am = 0;
    for (int j = 1; j < 62; j++) if (ad[j] > amx) { amx = ad[j]; am = j; }
    F[0] = amx / s;
    double mx2 = -1.0;
    for (int j = 0; j < 62; j++) {
        double v = (j >= am - 2 && j <= am + 2) ? -1.0 : ad[j];
        if (v > mx2) mx2 = v;
    }
    F[1] = mx2 / s;
    double m1 = 0.0, m2 = 0.0;
    for (int j = 0; j < 31; j++) { m1 += d2[j] * d2[j]; m2 += d2[j + 31] * d2[j + 31]; }
    m1 /= 31.0; m2 /= 31.0;
    F[2] = log((m2 + 1e-12) / (m1 + 1e-12));
    double cs[64]; cs[0] = x[0];
    for (int i = 1; i < 64; i++) cs[i] = cs[i - 1] + x[i];
    double f3 = 0.0;
    for (int t = 1; t < 64; t++) {
        double L = cs[t - 1] / (double)t;
        double R = (cs[63] - cs[t - 1]) / (64.0 - (double)t);
        double dv = fabs(R - L);
        if (dv > f3) f3 = dv;
    }
    F[3] = f3 / sd;
    double f4 = 0.0;
    for (int i = 0; i < 56; i++) {
        double sm = cs[i + 8] - (i ? cs[i - 1] : 0.0);
        double dv = fabs(x[i + 4] - sm / 9.0);
        if (dv > f4) f4 = dv;
    }
    F[4] = f4 / s;
    double f5 = 0.0;
    for (int i = 0; i < 64; i++) { double dv = fabs(x[i] - mu) / sd; if (dv > f5) f5 = dv; }
    F[5] = f5;
    double e1 = fabs(x[0] - x[1]), e2 = fabs(x[63] - x[62]);
    F[6] = (e1 > e2 ? e1 : e2) / s;
    double P1[12], P2[12];
    for (int k = 1; k <= 12; k++) {
        double q = 2.0 * cos(M_PI * (double)k / 32.0);
        double s1 = 0.0, s2 = 0.0, s0;
        for (int j = 0; j < 32; j++) { s0 = x[j] + q * s1 - s2; s2 = s1; s1 = s0; }
        P1[k - 1] = s1 * s1 + s2 * s2 - q * s1 * s2;
        s1 = 0.0; s2 = 0.0;
        for (int j = 32; j < 64; j++) { s0 = x[j] + q * s1 - s2; s2 = s1; s1 = s0; }
        P2[k - 1] = s1 * s1 + s2 * s2 - q * s1 * s2;
    }
    double r[12];
    for (int k = 0; k < 12; k++) r[k] = (P2[k] + 1e-12) / (P1[k] + 1e-12);
    double f7 = r[1]; int a7 = 1;
    for (int k = 2; k < 12; k++) if (r[k] > f7) { f7 = r[k]; a7 = k; }
    F[7] = f7;
    F[8] = (double)(a7 + 1);
    int k1 = 0, k2 = 0;
    for (int k = 1; k < 12; k++) {
        if (P1[k] > P1[k1]) k1 = k;
        if (P2[k] > P2[k2]) k2 = k;
    }
    F[9] = (double)(k1 - k2);
    F[10] = r[k1];
    double sc = b;
    for (int i = 0; i < nf; i++) sc += w[i] * ((F[i] - mu_a[i]) / sd_a[i]);
    *out = (unsigned char)(sc >= 0.0 ? 1 : 0);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != 0x414E4631 || nf < 1 || nf > 64 ||
        nw != 8 + 4L * (3L * nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *fm = (const float *)(wb + 8);
    const float *fs = fm + nf, *fw = fs + nf;
    float bf; memcpy(&bf, fw + nf, 4);
    double mua[64], sda[64], wa[64];
    for (int i = 0; i < nf; i++) {
        memcpy(&mua[i], fm + i, 4); memcpy(&sda[i], fs + i, 4); memcpy(&wa[i], fw + i, 4);
        if (!(sda[i] > 0.0)) { fprintf(stderr, "bad weights\n"); return 3; }
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        unsigned char pred;
        feats(xi, mua, sda, wa, (double)bf, nf, &pred);
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```