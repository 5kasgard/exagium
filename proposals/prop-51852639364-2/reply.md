```hypothesis
Family: label-feat-ridge — "anomaly-engineered features + L2 logistic regression". Instead of learning byte
lookup tables end-to-end (label-linear), I hard-code detectors matched to the three injection types in the card:
spike -> max |second difference|, level shift -> max prefix/suffix mean split, frequency change -> lag-1
autocorrelation and zero-crossing rates compared across the two window halves, plus global shape stats
(mean, std, max|z|, min/max, tail counts). A linear model on ~17 standardized features should separate these
rare, structured injections far better than 64 per-byte linear tables, since each anomaly type maps to one or
two features with huge margins. Cost: O(d) feature extraction per item, no 64x256 table walk, so ns/item
should be lower than label-linear too. Failure mode: if the checker's anomalies are subtler than the card
describes (or quantization to 256 levels destroys the spike/shift margins), dev accuracy will fall to the
majority floor (~0.895); if it does not beat label-linear on dev, the family does not work here.
```

```python
"""label-feat-ridge: engineered anomaly features + L2 logistic regression (deterministic, no RNG).
python3 -s -P train.py card.json train.in train.key weights.bin
Features per 64-byte window (double precision, byte values used directly):
 mean, std, max|z|, max|d1|, mean|d1|, max|d2|, max prefix/suffix mean shift,
 mean first half, mean second half, zero-cross counts (first/last half diffs),
 lag-1 autocorr (first/last half), count(|z|>3), count(|z|>5), min, max.
Weights file: int32 magic 0x31525446, d, F, C; float32 mu[F], sd[F], W[C][F], b[C]."""
import json, struct, sys

import numpy as np

LR, ITERS, L2 = 0.3, 5000, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    X = X.astype(np.float64)
    n = X.shape[1]
    m = X.mean(1)
    s = X.std(1)
    s = np.where(s > 0, s, 1.0)
    z = (X - m[:, None]) / s[:, None]
    d1 = np.diff(X, axis=1)
    d2 = X[:, 2:] - 2.0 * X[:, 1:-1] + X[:, :-2]
    pre = np.cumsum(X, axis=1)
    tot = pre[:, -1:]
    t = np.arange(1, n)
    a = pre[:, :-1] / t
    b = (tot - pre[:, :-1]) / (n - t)
    shift = np.abs(a - b).max(1)
    h = n // 2
    m1 = X[:, :h].mean(1)
    m2 = X[:, h:].mean(1)
    sgn = np.sign(d1)
    zc1 = (sgn[:, :h - 1] * sgn[:, 1:h] < 0).sum(1).astype(np.float64)
    zc2 = (sgn[:, h - 1:-1] * sgn[:, h:] < 0).sum(1).astype(np.float64)
    X1 = X[:, :h] - m1[:, None]
    X2 = X[:, h:] - m2[:, None]
    v1 = (X1 * X1).sum(1)
    v2 = (X2 * X2).sum(1)
    ac1 = (X1[:, 1:] * X1[:, :-1]).sum(1) / np.where(v1 > 0, v1, 1.0)
    ac2 = (X2[:, 1:] * X2[:, :-1]).sum(1) / np.where(v2 > 0, v2, 1.0)
    cols = [m, s, np.abs(z).max(1), np.abs(d1).max(1), np.abs(d1).mean(1),
            np.abs(d2).max(1), shift, m1, m2, zc1, zc2, ac1, ac2,
            (np.abs(z) > 3).sum(1).astype(np.float64),
            (np.abs(z) > 5).sum(1).astype(np.float64),
            X.min(1), X.max(1)]
    return np.stack(cols, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = ((F - mu) / sd).astype(np.float64)
    n = Z.shape[0]
    W = np.zeros((C, Z.shape[1]))
    bias = np.zeros(C)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    for _ in range(ITERS):
        S = Z @ W.T + bias
        S = S - S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = G.T @ Z + L2 * W
        gb = G.sum(0)
        W -= LR * gW
        bias -= LR * gb
    out = struct.pack("<4i", 0x31525446, d, Z.shape[1], C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-feat-ridge: ./infer weights.bin in.rec N
 * Reads int32 header (magic 0x31525446, d, F, C), float32 mu[F], sd[F], W[C][F], b[C].
 * For each d-byte record: extract the same features as train.py (doubles), standardize,
 * score each class, output argmax class byte (first max wins). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 64
#define MAXF 64

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void extract(const unsigned char *x, int n, double *f) {
    double X[MAXD], d1[MAXD], d2[MAXD], pre[MAXD];
    double m = 0, s = 0, S = 0;
    for (int i = 0; i < n; i++) { X[i] = (double)x[i]; m += X[i]; }
    m /= n;
    for (int i = 0; i < n; i++) { double v = X[i] - m; s += v * v; S += X[i]; pre[i] = S; }
    s = sqrt(s / n);
    if (s <= 0) s = 1.0;
    double maxz = 0, mx = X[0], mn = X[0];
    int c3 = 0, c5 = 0;
    for (int i = 0; i < n; i++) {
        double z = fabs((X[i] - m) / s);
        if (z > maxz) maxz = z;
        if (z > 3) c3++;
        if (z > 5) c5++;
        if (X[i] > mx) mx = X[i];
        if (X[i] < mn) mn = X[i];
    }
    double maxd1 = 0, meand1 = 0;
    for (int i = 0; i + 1 < n; i++) {
        d1[i] = X[i + 1] - X[i];
        if (fabs(d1[i]) > maxd1) maxd1 = fabs(d1[i]);
        meand1 += fabs(d1[i]);
    }
    meand1 /= (n - 1);
    double maxd2 = 0;
    for (int i = 0; i + 2 < n; i++) {
        d2[i] = X[i + 2] - 2.0 * X[i + 1] + X[i];
        if (fabs(d2[i]) > maxd2) maxd2 = fabs(d2[i]);
    }
    double shift = 0;
    for (int t = 1; t < n; t++) {
        double a = pre[t - 1] / t;
        double b = (S - pre[t - 1]) / (n - t);
        if (fabs(a - b) > shift) shift = fabs(a - b);
    }
    int h = n / 2;
    double m1 = 0, m2 = 0;
    for (int i = 0; i < h; i++) m1 += X[i];
    for (int i = h; i < n; i++) m2 += X[i];
    m1 /= h; m2 /= (n - h);
    int zc1 = 0, zc2 = 0;
    for (int i = 0; i + 1 < h - 1; i++)
        if (d1[i] * d1[i + 1] < 0) zc1++;
    for (int i = h - 1; i + 1 < n - 1; i++)
        if (d1[i] * d1[i + 1] < 0) zc2++;
    double v1 = 0, v2 = 0, ac1 = 0, ac2 = 0;
    for (int i = 0; i < h; i++) { double v = X[i] - m1; v1 += v * v; }
    for (int i = h; i < n; i++) { double v = X[i] - m2; v2 += v * v; }
    for (int i = 1; i < h; i++) ac1 += (X[i] - m1) * (X[i - 1] - m1);
    for (int i = h + 1; i < n; i++) ac2 += (X[i] - m2) * (X[i - 1] - m2);
    ac1 = v1 > 0 ? ac1 / v1 : 0.0;
    ac2 = v2 > 0 ? ac2 / v2 : 0.0;
    int i = 0;
    f[i++] = m; f[i++] = s; f[i++] = maxz; f[i++] = maxd1; f[i++] = meand1;
    f[i++] = maxd2; f[i++] = shift; f[i++] = m1; f[i++] = m2;
    f[i++] = (double)zc1; f[i++] = (double)zc2; f[i++] = ac1; f[i++] = ac2;
    f[i++] = (double)c3; f[i++] = (double)c5; f[i++] = mn; f[i++] = mx;
}

static float rd_f32(const unsigned char *p) {
    uint32_t u = p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = w[0] | w[1] << 8 | w[2] << 16 | (int32_t)w[3] << 24;
    int32_t d = w[4] | w[5] << 8 | w[6] << 16 | (int32_t)w[7] << 24;
    int32_t F = w[8] | w[9] << 8 | w[10] << 16 | (int32_t)w[11] << 24;
    int32_t C = w[12] | w[13] << 8 | w[14] << 16 | (int32_t)w[15] << 24;
    if (magic != 0x31525446 || d < 1 || d > MAXD || F < 1 || F > MAXF || C < 1 || C > 256 ||
        nw != 16L + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const unsigned char *pmu = w + 16, *psd = pmu + 4L * F, *pW = psd + 4L * F, *pb = pW + 4L * F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double feat[MAXF], sc[256];
    unsigned char rec[MAXD];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        pos += 4;
        if ((int32_t)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(rec, x + pos, d);
        pos += d;
        extract(rec, d, feat);
        for (int c = 0; c < C; c++) {
            double s = rd_f32(pb + 4L * c);
            for (int j = 0; j < F; j++) {
                double sd = rd_f32(psd + 4L * j);
                if (sd <= 0) sd = 1.0;
                double z = (feat[j] - rd_f32(pmu + 4L * j)) / sd;
                s += z * rd_f32(pW + 4L * ((long)c * F + j));
            }
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```