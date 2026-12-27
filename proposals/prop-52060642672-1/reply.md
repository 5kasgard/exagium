```hypothesis
Family: "anolytic" — hand-crafted signal-shape features + logistic regression (a small analytic probe family, distinct from table/MLP/knn/gbdt/ngram/wisard families).
Rationale: the three injected anomaly types have direct closed-form signatures in a per-record standardized 64-sample window: a spike makes |z[t]-(z[t-1]+z[t+1])/2| and |d2| jump at isolated points; a level shift makes |mean(second half)-mean(first half)| and the boundary |d1| large; a frequency change moves local-max counts and mean|d1| between halves. ~13 cheap scalar features should let a linear model reach ~0.98 dev accuracy at a few thousand instructions per item — above label-linear (0.9595) at comparable or lower cost, and near feat-mlp (0.9860) at ~100x lower cost.
Disconfirming result: if dev accuracy stays at or below label-linear (0.9595) on tuning runs, the features do not separate the anomaly types and the family fails.
```
```python
"""anolytic: analytic shape features + logistic regression for the anomaly card.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features are computed on each 64-byte window standardized by its own mean/std, so they are
invariant to the sinusoid's offset/amplitude: spike and curvature probes (top-2 |second
difference|, max |d1|, max |d2|, counts above thresholds, max deviation from a 5-sample
median), level-shift probes (|half-mean gap|, |half mean|d1| gap|), and frequency-change
probes (|peak-count gap| between halves, ratio of second-difference dispersion between
halves, lag-1 autocorrelation). Weights file: int32 magic 0x414E4631, K, C, d=64;
float32 fmean[K], finv[K], W[K][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.02, 1e-4, 64, 600000, 100
MAGIC, D = 0x414E4631, 64


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def maxmed(z):
    sl = np.stack([z[:, t - 2:t + 3] for t in range(2, 62)], axis=1)  # (n, 60, 5)
    med = np.median(sl, axis=2)
    return np.abs(z[:, 2:62] - med).max(1)


def feats(X):
    X = X.astype(np.float64)
    m = X.mean(axis=1, keepdims=True)
    s = X.std(axis=1, keepdims=True)
    s[s < 1e-9] = 1.0
    z = (X - m) / s
    d1 = z[:, 1:] - z[:, :-1]                                  # (n, 63)
    d2 = z[:, 2:] - 2.0 * z[:, 1:-1] + z[:, :-2]               # (n, 62)
    amid = np.abs(d2) / 2.0                                    # |z[t]-(z[t-1]+z[t+1])/2|
    ad1 = np.abs(d1)
    top = np.sort(amid, axis=1)[:, ::-1]
    m1, m2 = z[:, :32].mean(axis=1), z[:, 32:].mean(axis=1)
    a1, a2 = ad1[:, :31].mean(axis=1), ad1[:, 32:].mean(axis=1)
    pk1 = ((z[:, 1:31] > z[:, 0:30]) & (z[:, 1:31] >= z[:, 2:32])).sum(axis=1)
    pk2 = ((z[:, 33:63] > z[:, 32:62]) & (z[:, 33:63] >= z[:, 34:64])).sum(axis=1)
    s21, s22 = d2[:, :31].std(axis=1), d2[:, 31:].std(axis=1)
    F = np.stack([
        top[:, 0], top[:, 1], ad1.max(axis=1), ad1.mean(axis=1),
        np.abs(m2 - m1), np.abs(a2 - a1), np.abs(pk1 - pk2).astype(np.float64),
        (amid > 1.5).sum(axis=1).astype(np.float64),
        (ad1 > 2.0).sum(axis=1).astype(np.float64),
        maxmed(z), s21 / (s22 + 1e-9),
        (z[:, 1:] * z[:, :-1]).mean(axis=1),
        np.abs(d2).max(axis=1),
    ], axis=1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    n, K = F.shape
    fm = F.mean(axis=0)
    fs = F.std(axis=0)
    fs[fs < 1e-9] = 1.0
    Z = ((F - fm) / fs).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W = np.zeros((K, C), np.float32)
    b = np.zeros(C, np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s0 in range(0, n, BATCH):
            idx = order[s0:s0 + BATCH]
            zz, yy = Z[idx], y[idx]
            S = zz @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            gW = (zz.T @ P / len(yy)).astype(np.float32) + L2 * W
            gb = (P.sum(axis=0) / len(yy)).astype(np.float32)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, K, C, D)
    out += fm.astype("<f4").tobytes() + fs.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* anolytic infer: ./infer weights.bin in.rec N
 * Reads N 64-byte records, computes the same 13 analytic features as train.py
 * (in double), applies the stored standardized linear model, and writes the
 * argmax class byte per record. Weights: int32 magic 0x414E4631, K, C, d;
 * float32 fmean[K], finv[K], W[K][C], b[C]. */
#include <math.h>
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

static double mean_n(const double *v, int a, int b) { /* [a, b) */
    double s = 0; for (int i = a; i < b; i++) s += v[i];
    return s / (b - a);
}

static double std_n(const double *v, int a, int b) {
    double m = mean_n(v, a, b), s = 0;
    for (int i = a; i < b; i++) { double d = v[i] - m; s += d * d; }
    return sqrt(s / (b - a));
}

static void sort5(double *a) {
    for (int i = 1; i < 5; i++) { double x = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > x) { a[j + 1] = a[j]; j--; }
        a[j + 1] = x; }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4631) { fprintf(stderr, "bad weights\n"); return 3; }
    int K = hd[1], C = hd[2], d = hd[3];
    if (K < 1 || K > 1024 || C < 1 || C > 256 || d != 64 ||
        nw != 16 + 4L * (2L * K + (long)K * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *fm = (const float *)(hd + 4), *finv = fm + K;
    const float *W = finv + K, *b = W + (long)K * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double z[64], d1[63], d2[62], amid[62], ad1[63], half[5];
    double F[13], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double m = 0;
        for (int t = 0; t < 64; t++) m += xi[t];
        m /= 64.0;
        double s = 0;
        for (int t = 0; t < 64; t++) { double v = xi[t] - m; s += v * v; }
        s = sqrt(s / 64.0); if (s < 1e-9) s = 1.0;
        for (int t = 0; t < 64; t++) z[t] = (xi[t] - m) / s;
        for (int t = 0; t < 63; t++) { d1[t] = z[t + 1] - z[t]; ad1[t] = fabs(d1[t]); }
        for (int t = 0; t < 62; t++) {
            d2[t] = z[t + 2] - 2.0 * z[t + 1] + z[t];
            amid[t] = fabs(d2[t]) / 2.0;
        }
        double top1 = 0, top2 = 0, mad1 = 0, sad1 = 0;
        for (int t = 0; t < 62; t++) {
            if (amid[t] > top1) { top2 = top1; top1 = amid[t]; } else if (amid[t] > top2) top2 = amid[t];
        }
        for (int t = 0; t < 63; t++) { if (ad1[t] > mad1) mad1 = ad1[t]; sad1 += ad1[t]; }
        double m1 = mean_n(z, 0, 32), m2 = mean_n(z, 32, 64);
        double a1 = 0, a2 = 0;
        for (int t = 0; t < 31; t++) a1 += ad1[t];
        for (int t = 32; t < 63; t++) a2 += ad1[t];
        a1 /= 31.0; a2 /= 31.0;
        int pk1 = 0, pk2 = 0, c15 = 0, c20 = 0;
        for (int t = 1; t <= 30; t++) if (z[t] > z[t - 1] && z[t] >= z[t + 1]) pk1++;
        for (int t = 33; t <= 62; t++) if (z[t] > z[t - 1] && z[t] >= z[t + 1]) pk2++;
        for (int t = 0; t < 62; t++) if (amid[t] > 1.5) c15++;
        for (int t = 0; t < 63; t++) if (ad1[t] > 2.0) c20++;
        double maxmed = 0;
        for (int t = 2; t <= 61; t++) {
            for (int j = 0; j < 5; j++) half[j] = z[t - 2 + j];
            sort5(half);
            double r = fabs(z[t] - half[2]);
            if (r > maxmed) maxmed = r;
        }
        double s21 = std_n(d2, 0, 31), s22 = std_n(d2, 31, 62);
        double mdd2 = 0;
        for (int t = 0; t < 62; t++) if (fabs(d2[t]) > mdd2) mdd2 = fabs(d2[t]);
        double ac = 0;
        for (int t = 1; t < 64; t++) ac += z[t] * z[t - 1];
        ac /= 63.0;
        F[0] = top1; F[1] = top2; F[2] = mad1; F[3] = sad1 / 63.0;
        F[4] = fabs(m2 - m1); F[5] = fabs(a2 - a1); F[6] = (double)(pk1 > pk2 ? pk1 - pk2 : pk2 - pk1);
        F[7] = (double)c15; F[8] = (double)c20; F[9] = maxmed;
        F[10] = s21 / (s22 + 1e-9); F[11] = ac; F[12] = mdd2;
        for (int c = 0; c < C; c++) {
            double v = b[c];
            for (int j = 0; j < K; j++) v += (double)((F[j] - fm[j]) * finv[j]) * W[(long)j * C + c];
            sc[c] = v;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```