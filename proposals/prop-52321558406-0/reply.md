```hypothesis
Family: label-anofeat — a small engineered-feature anomaly detector plus logistic head, a new family
(not linear-on-bytes, not trees/knn/ngram/mlp/wisard). The three injected anomaly types (spike, level
shift, frequency change) are exactly captured by six cheap features computed from the 64 decoded
samples: max normalized second difference (spike), robust max-z vs median/MAD (spike), max split-mean
difference (level shift), zero-crossing-rate and roughness ratios between halves (frequency change),
and a 10-bin DFT power-difference between halves (frequency change). A deterministic full-batch
logistic regression on these standardized features with an accuracy-tuned decision threshold (chosen
on the card's tuning split, last 20% of train.in) should beat label-linear, which must learn these
nonlinear contrast features from raw bytes through a table lookup. Failure mode: if dev accuracy of
label-anofeat is <= label-linear, the engineered features are not capturing the injected anomaly
types and the family should be dropped.
```

```python
"""label-anofeat: engineered anomaly features + logistic head for 64-sample byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (computed on decoded samples x = b*8/255 - 4):
 f0 max|second difference|/sd            (spike)
 f1 max|x-median|/(1.4826*MAD)           (spike, robust)
 f2 max over splits 16..48 |mean L - mean R|/sd   (level shift)
 f3 |zcr(first half) - zcr(second half)| (frequency change)
 f4 max/min roughness ratio of halves    (frequency change)
 f5 max_k |P1[k]-P2[k]|/(sum P) k=1..10, per-half 32-point DFT power (frequency change)
Logistic regression, full-batch GD, L2 1e-3, 8000 iters. Threshold tuned on last 20% of train.in,
then model retrained on all of train. Weights file: b"ANF1", nF, 0, mean[nF], sd[nF], W[nF], bias, threshold (f32)."""
import json, struct, sys
import numpy as np

SEED = 1
NF = 6
MAGIC = 0x31464E41  # "ANF1" little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def decode(b):
    return b.astype(np.float64) * 8.0 / 255.0 - 4.0


def dft_powers(h):
    # h: (n,32) -> (n,10) powers at k=1..10
    j = np.arange(32)
    P = np.zeros((h.shape[0], 10))
    for k in range(1, 11):
        ang = 2.0 * np.pi * k * j / 32.0
        c = np.cos(ang)[None, :]
        s = np.sin(ang)[None, :]
        P[:, k - 1] = (h @ c.T) ** 2 + (h @ s.T) ** 2
    return P / 32.0


def features(X):
    n, d = X.shape
    F = np.zeros((n, NF))
    sd = X.std(axis=1) + 1e-9
    d2 = np.abs(X[:, :-2] - 2.0 * X[:, 1:-1] + X[:, 2:]).max(axis=1)
    F[:, 0] = d2 / sd
    med = np.median(X, axis=1)
    mad = np.median(np.abs(X - med[:, None]), axis=1) * 1.4826 + 1e-9
    F[:, 1] = np.abs(X - med[:, None]).max(axis=1) / mad
    best = np.zeros(n)
    for s in range(16, 49):
        v = np.abs(X[:, :s].mean(axis=1) - X[:, s:].mean(axis=1)) / sd
        best = np.maximum(best, v)
    F[:, 2] = best
    m = X.mean(axis=1, keepdims=True)
    sgn = np.sign(X - m)
    a, b = d // 2
    z0 = (np.abs(np.diff(sgn[:, :b], axis=1)).sum(axis=1) / 2.0) / (b - 1.0)
    z1 = (np.abs(np.diff(sgn[:, b:], axis=1)).sum(axis=1) / 2.0) / (d - b - 1.0)
    F[:, 3] = np.abs(z0 - z1)
    r0 = np.abs(np.diff(X[:, :b], axis=1)).mean(axis=1) + 1e-9
    r1 = np.abs(np.diff(X[:, b:], axis=1)).mean(axis=1) + 1e-9
    F[:, 4] = np.maximum(r0, r1) / np.minimum(r0, r1)
    P0, P1 = dft_powers(X[:, :b]), dft_powers(X[:, b:])
    F[:, 5] = np.abs(P0 - P1).max(axis=1) / (P0.sum(axis=1) + P1.sum(axis=1) + 1e-9)
    return F


def fit(F, y, iters):
    mu, s = F.mean(axis=0), F.std(axis=0) + 1e-9
    Z = (F - mu) / s
    n, k = Z.shape
    w = np.zeros(k)
    b = 0.0
    for it in range(iters):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = p - y
        gw = Z.T @ g / n + 1e-3 * w
        gb = g.mean()
        w -= 0.5 * gw
        b -= 0.5 * gb
    return mu, s, w, b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    recs = records(sys.argv[2])
    X = decode(np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d))
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = len(y)
    F = features(X)
    # tuning split: last 20% of train.in, file order
    cut = n - n // 5
    mu, s, w, b = fit(F[:cut], y[:cut], 8000)
    sc = 1.0 / (1.0 + np.exp(-(((F[cut:] - mu) / s) @ w + b)))
    cand = np.unique(sc)
    cand = np.concatenate(([0.0], (cand[1:] + cand[:-1]) / 2.0, [1.0]))
    best_t, best_a = 0.5, -1.0
    for t in cand:
        acc = ((sc >= t).astype(np.int64) == y[cut:].astype(np.int64)).mean()
        if acc > best_a:
            best_a, best_t = acc, t
    # final model on all of train, threshold from tuning split
    mu, s, w, b = fit(F, y, 8000)
    out = struct.pack("<4sii", b"ANF1", NF, 0)
    out += mu.astype("<f4").tobytes()
    out += s.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<ff", b, best_t)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * weights.bin: "ANF1", nF(=6), 0, mean[nF], sd[nF], W[nF] (f32), bias (f32), threshold (f32).
 * For each 64-byte record: decode x = b*8/255-4, compute the six features, standardize,
 * logistic score; output byte 1 if score >= threshold else 0. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 6
#define D 64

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median_of(const double *v, int n) {
    double t[D];
    memcpy(t, v, sizeof(double) * n);
    qsort(t, n, sizeof(double), cmpd);
    return n % 2 ? t[n / 2] : 0.5 * (t[n / 2 - 1] + t[n / 2]);
}

static void dft_powers(const double *h, int m, double *P) {
    for (int k = 1; k <= 10; k++) {
        double cs = 0.0, sn = 0.0;
        for (int j = 0; j < m; j++) {
            double a = 2.0 * M_PI * k * j / (double)m;
            cs += h[j] * cos(a);
            sn += h[j] * sin(a);
        }
        P[k - 1] = (cs * cs + sn * sn) / (double)m;
    }
}

static void features(const double *x, double *F) {
    double mean = 0.0;
    for (int i = 0; i < D; i++) mean += x[i];
    mean /= D;
    double var = 0.0;
    for (int i = 0; i < D; i++) var += (x[i] - mean) * (x[i] - mean);
    var /= D;
    double sd = sqrt(var) + 1e-9;
    /* f0: max |second difference| */
    double m0 = 0.0;
    for (int i = 0; i + 2 < D; i++) {
        double v = fabs(x[i] - 2.0 * x[i + 1] + x[i + 2]);
        if (v > m0) m0 = v;
    }
    F[0] = m0 / sd;
    /* f1: robust max-z vs median/MAD */
    double med = median_of(x, D);
    double absdev[D];
    for (int i = 0; i < D; i++) absdev[i] = fabs(x[i] - med);
    double mad = median_of(absdev, D) * 1.4826 + 1e-9;
    double m1 = 0.0;
    for (int i = 0; i < D; i++) if (absdev[i] > m1) m1 = absdev[i];
    F[1] = m1 / mad;
    /* f2: max split-mean difference, s = 16..48 */
    double m2 = 0.0;
    for (int s = 16; s <= 48; s++) {
        double a = 0.0, b = 0.0;
        for (int i = 0; i < s; i++) a += x[i];
        for (int i = s; i < D; i++) b += x[i];
        double v = fabs(a / s - b / (D - s)) / sd;
        if (v > m2) m2 = v;
    }
    F[2] = m2;
    /* f3: zero-crossing-rate difference of halves (about the window mean) */
    int h = D / 2, z0 = 0, z1 = 0;
    for (int i = 0; i + 1 < h; i++) if ((x[i] - mean) * (x[i + 1] - mean) < 0) z0++;
    for (int i = h; i + 1 < D; i++) if ((x[i] - mean) * (x[i + 1] - mean) < 0) z1++;
    double zz0 = 0.5 * z0 / (double)(h - 1), zz1 = 0.5 * z1 / (double)(D - h - 1);
    F[3] = fabs(zz0 - zz1);
    /* f4: roughness ratio of halves */
    double r0 = 0.0, r1 = 0.0;
    for (int i = 0; i + 1 < h; i++) r0 += fabs(x[i + 1] - x[i]);
    for (int i = h; i + 1 < D; i++) r1 += fabs(x[i + 1] - x[i]);
    r0 = r0 / (h - 1) + 1e-9;
    r1 = r1 / (D - h - 1) + 1e-9;
    double hi = r0 > r1 ? r0 : r1, lo = r0 < r1 ? r0 : r1;
    F[4] = hi / lo;
    /* f5: DFT power difference between halves, k = 1..10 */
    double P0[10], P1[10];
    dft_powers(x, h, P0);
    dft_powers(x + h, D - h, P1);
    double s0 = 0.0, s1 = 0.0, mx = 0.0;
    for (int k = 0; k < 10; k++) {
        s0 += P0[k]; s1 += P1[k];
        double v = fabs(P0[k] - P1[k]);
        if (v > mx) mx = v;
    }
    F[5] = mx / (s0 + s1 + 1e-9);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || memcmp(wb, "ANF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nF, spare;
    memcpy(&nF, wb + 4, 4);
    memcpy(&spare, wb + 8, 4);
    if (nF != NF || nw != 12 + 4L * (3 * NF + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *sg = mu + NF, *W = sg + NF;
    float bias, thr;
    memcpy(&bias, W + NF, 4);
    memcpy(&thr, W + NF + 1, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *r = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double xx[D], F[NF], z = bias;
        for (int j = 0; j < D; j++) xx[j] = (double)r[j] * 8.0 / 255.0 - 4.0;
        features(xx, F);
        for (int j = 0; j < NF; j++) z += (double)W[j] * ((F[j] - (double)mu[j]) / (double)sg[j]);
        double p = 1.0 / (1.0 + exp(-z));
        unsigned char out = p >= (double)thr ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```