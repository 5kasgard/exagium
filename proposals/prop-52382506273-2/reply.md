```hypothesis
Family: label-featanom — hand-crafted sinusoid-disruption features plus L2-regularized logistic
regression. The three anomaly types are localized structural events: a spike is a large one-sided
second difference (|x_t - (x_{t-1}+x_{t+1})/2|), a level shift is a large gap between adjacent window
means, a frequency change is a shift in first-difference energy / zero-crossing rate between window
halves. Raw-byte logistic (label-linear) must learn these operators implicitly from scarce positives
(9.5%); explicit features should reach higher dev accuracy at a fraction of the cost (16 features vs
64x256 lookup accumulations). Failure mode: if no single feature separates well and the linear
head over label-linear's full lookup tables wins on dev, the family is rejected.
```

```python
"""Feature-based anomaly family (label-featanom) for 64-byte windows of a noisy sinusoid.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features are hand-crafted disruption detectors: spike kernels (centered vs neighbours at lags 1, 2, 3),
level shifts (adjacent window-mean gaps, widths 4 and 8), frequency-change cues (halves difference of
mean |dx|, rolling |dx|-energy shift, zero-crossing-rate difference of dx), and shape stats.
Standardized, then L2 logistic regression (softmax, 2 classes) trained with Adam, minibatch 64,
positive class weighted 1.5 to counter the 9.5% base rate. Fixed constants, no tuning.
Weights format: int32 magic 0x31464153, F, C; then float32 mu[F], sd[F], W[F][C], b[C].
infer.c recomputes the same features from raw bytes; keep feature order identical."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS, POSW = 1, 3e-3, 1e-4, 64, 200, 1.5
MAGIC = 0x31464153


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def top3_mean(a):
    s = np.sort(a, axis=1)
    return s[:, -3:].mean(axis=1)


def features(X):
    x = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    n, d = x.shape
    d1 = np.diff(x, axis=1)                      # (n, d-1)
    d2 = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]   # (n, d-2)
    c2 = np.abs(x[:, 1:-1] - 0.5 * (x[:, :-2] + x[:, 2:]))
    c4 = np.abs(x[:, 2:-2] - 0.5 * (x[:, :-4] + x[:, 4:]))
    c3 = np.abs(x[:, 3:-3] - 0.5 * (x[:, :-6] + x[:, 6:]))
    ad = np.abs(d1)
    # level shifts: adjacent window-mean gaps
    def shift(w):
        cs = np.cumsum(np.concatenate([np.zeros((n, 1)), x], axis=1), axis=1)
        best = np.zeros(n)
        for t in range(w, d - w):
            r = (cs[:, t + w] - cs[:, t]) / w
            l = (cs[:, t] - cs[:, t - w]) / w
            best = np.maximum(best, np.abs(r - l))
        return best
    # rolling |dx|-energy shift
    ca = np.cumsum(np.concatenate([np.zeros((n, 1)), ad], axis=1), axis=1)
    best = np.zeros(n)
    for t in range(8, (d - 1) - 8):
        r = (ca[:, t + 8] - ca[:, t]) / 8
        l = (ca[:, t] - ca[:, t - 8]) / 8
        best = np.maximum(best, np.abs(r - l))
    # zero-crossing rate of dx, halves difference
    zc = (np.diff(np.sign(d1), axis=1) != 0).astype(np.float64)
    h = (d - 1) // 2
    F = [c2.max(1), top3_mean(c2), c2.mean(1), c4.max(1), c3.max(1),
         shift(8), shift(4),
         np.abs(ad[:, h:].mean(1) - ad[:, :h].mean(1)), best,
         np.abs(zc[:, h:].sum(1) - zc[:, :h].sum(1)),
         np.abs(x).max(1), x.std(1),
         ad.mean(1), ad.max(1), top3_mean(ad), np.abs(d2).max(1)]
    return np.stack(F, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Fm = features(X)
    F = Fm.shape[1]
    mu, sd = Fm.mean(0), Fm.std(0)
    sd[sd == 0] = 1.0
    Z = (Fm - mu) / sd
    sw = np.where(y == 1, POSW, 1.0)
    rng = np.random.default_rng(SEED)
    W = np.zeros((F, C)); b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    n = len(y); t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, ww = Z[idx], y[idx], sw[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P *= ww[:, None]
            gW = Z[idx].T @ P / ww.sum() + L2 * W
            gb = P.sum(0) / ww.sum()
            t += 1
            for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= 0.9; m += 0.1 * g; v *= 0.999; v += 0.001 * g * g
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, F, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featanom: ./infer weights.bin in.rec N
 * Recomputes the hand-crafted disruption features (same order as train.py) from each 64-byte
 * record, standardizes with stored mu/sd, and emits the argmax class as a 1-byte record.
 * Weights: int32 magic 0x31464153, F, C; float32 mu[F], sd[F], W[F][C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define MAGIC 0x31464153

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

static double top3_mean(const double *a, int n) {
    double *s = malloc(sizeof(double) * n);
    memcpy(s, a, sizeof(double) * n);
    qsort(s, n, sizeof(double), cmpd);
    double m = (s[n - 1] + s[n - 2] + s[n - 3]) / 3.0;
    free(s);
    return m;
}

#define NF 16

static void features(const unsigned char *bb, double *f) {
    double x[D], c2[D - 2], c4[D - 4], c3[D - 6], ad[D - 1], d2[D - 2];
    for (int i = 0; i < D; i++) x[i] = bb[i] * 8.0 / 255.0 - 4.0;
    for (int t = 1; t <= D - 2; t++) c2[t - 1] = fabs(x[t] - 0.5 * (x[t - 1] + x[t + 1]));
    for (int t = 2; t <= D - 3; t++) c4[t - 2] = fabs(x[t] - 0.5 * (x[t - 2] + x[t + 2]));
    for (int t = 3; t <= D - 4; t++) c3[t - 3] = fabs(x[t] - 0.5 * (x[t - 3] + x[t + 3]));
    for (int t = 0; t < D - 1; t++) ad[t] = fabs(x[t + 1] - x[t]);
    for (int t = 1; t <= D - 2; t++) d2[t - 1] = x[t + 1] - 2 * x[t] + x[t - 1];
    double mx = c2[0], me = 0;
    for (int t = 0; t < D - 2; t++) { if (c2[t] > mx) mx = c2[t]; me += c2[t]; }
    f[0] = mx; f[1] = top3_mean(c2, D - 2); f[2] = me / (D - 2);
    mx = c4[0]; for (int t = 1; t < D - 4; t++) if (c4[t] > mx) mx = c4[t];
    f[3] = mx;
    mx = c3[0]; for (int t = 1; t < D - 6; t++) if (c3[t] > mx) mx = c3[t];
    f[4] = mx;
    /* level shifts: adjacent window-mean gaps, widths 8 and 4 */
    for (int w = 0, fi = 5; w < 2; w++, fi++) {
        int ws = w == 0 ? 8 : 4;
        double best = 0.0;
        for (int t = ws; t < D - ws; t++) {
            double r = 0, l = 0;
            for (int u = t; u < t + ws; u++) r += x[u];
            for (int u = t - ws; u < t; u++) l += x[u];
            double g = fabs(r / ws - l / ws);
            if (g > best) best = g;
        }
        f[fi] = best;
    }
    /* halves difference of mean |dx| */
    int h = (D - 1) / 2;
    double e1 = 0, e2 = 0;
    for (int t = 0; t < h; t++) e1 += ad[t];
    for (int t = h; t < D - 1; t++) e2 += ad[t];
    f[7] = fabs(e2 / (D - 1 - h) - e1 / h);
    /* rolling |dx|-energy shift, width 8 */
    double best = 0.0;
    for (int t = 8; t < (D - 1) - 8; t++) {
        double r = 0, l = 0;
        for (int u = t; u < t + 8; u++) r += ad[u];
        for (int u = t - 8; u < t; u++) l += ad[u];
        double g = fabs(r / 8.0 - l / 8.0);
        if (g > best) best = g;
    }
    f[8] = best;
    /* zero-crossing rate of dx, halves difference */
    double z1 = 0, z2 = 0;
    for (int t = 1; t < h; t++) z1 += ((x[t + 1] - x[t]) * (x[t] - x[t - 1]) < 0);
    for (int t = h; t < D - 1; t++) z2 += ((x[t + 1] - x[t]) * (x[t] - x[t - 1]) < 0);
    f[9] = fabs(z2 - z1);
    mx = fabs(x[0]); double m2 = 0;
    for (int t = 0; t < D; t++) { if (fabs(x[t]) > mx) mx = fabs(x[t]); m2 += x[t]; }
    m2 /= D;
    double var = 0;
    for (int t = 0; t < D; t++) var += (x[t] - m2) * (x[t] - m2);
    f[10] = mx; f[11] = sqrt(var / D);
    double ae = 0; double amx = ad[0];
    for (int t = 0; t < D - 1; t++) { ae += ad[t]; if (ad[t] > amx) amx = ad[t]; }
    f[12] = ae / (D - 1); f[13] = amx;
    f[14] = top3_mean(ad, D - 1);
    mx = fabs(d2[0]); for (int t = 1; t < D - 2; t++) if (fabs(d2[t]) > mx) mx = fabs(d2[t]);
    f[15] = mx;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != NF || C < 1 || C > 256 || nw != 12 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 3), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        int best = 0;
        for (int c = 0; c < C; c++) {
            double sc = b[c];
            for (int j = 0; j < F; j++) sc += (f[j] - mu[j]) / sd[j] * W[(long)j * C + c];
            s[c] = sc;
        }
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = c;
        unsigned char ob = (unsigned char)best;
        put_rec(stdout, &ob, 1);
    }
    return 0;
}
```