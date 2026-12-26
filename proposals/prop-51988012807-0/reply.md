```hypothesis
Family: label-rulefeat — a hand-crafted "anomaly detector" feature set decoded from the bytes (spike score via max |second difference|, max/mean residual from a 5-tap moving average, best split-point mean jump for level shifts, roughness ratios for frequency changes), standardized on train, then a single L2-regularized logistic unit fit by deterministic full-batch gradient descent. Why it should win: the anomalies are generative, physically-motivated events on smooth sinusoids; a linear model on raw quantized bytes must learn sinusoid phase/amplitude nuisance structure from scratch, while these 8 features are almost sufficient statistics for spike / level-shift / frequency-change events, giving a much better-separated representation at trivial cost (a few hundred flops per item vs 64 table lookups). Weights are just (mu, 1/sd, w, b) float32, so infer.c recomputes the same features in double and thresholds. Falsification: if dev accuracy of label-rulefeat is <= label-linear's, the features are not capturing the injected anomaly types (e.g. shifts are subtler than assumed) and the family should be dropped.
```

```python
"""label-rulefeat: 8 hand-crafted anomaly features + logistic unit.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights: int32 magic 0x31524C41, int32 m, float32 mu[m], inv_sd[m], w[m], b."""
import json, struct, sys
import numpy as np

MAGIC, M, LR, ITERS, L2, EPS = 0x31524C41, 8, 0.5, 800, 1e-3, 1e-9


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):  # X: (n,64) float64 decoded
    n = X.shape[0]
    d2 = X[:, 2:] - 2.0 * X[:, 1:-1] + X[:, :-2]
    f1 = np.abs(d2).max(axis=1)
    c = np.cumsum(np.hstack([np.zeros((n, 1)), X]), axis=1)
    m5 = (c[:, 6] - c[:, 1]) / 5.0  # mean of x[i-2..i+2] at i=2..61 -> indices
    r = X[:, 2:62] - m5
    f2 = np.abs(r).max(axis=1)
    f3 = np.zeros(n)
    for t in range(8, 57, 4):
        f3 = np.maximum(f3, np.abs(X[:, t:].mean(axis=1) - X[:, :t].mean(axis=1)))
    f4 = X.std(axis=1)
    f5 = d2.std(axis=1) / (f4 + EPS)
    f6 = np.abs(X[:, 1:] - X[:, :-1]).max(axis=1)
    f7 = np.abs(r).mean(axis=1) / (f4 + EPS)
    f8 = np.abs(X[:, 48:].mean(axis=1) - X[:, :16].mean(axis=1))
    return np.stack([f1, f2, f3, f4, f5, f6, f7, f8], axis=1)


def main():
    json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    X = Xb.astype(np.float64) / 255.0 * 8.0 - 4.0
    F = feats(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0); sd[sd < EPS] = 1.0
    Z = (F - mu) / sd
    w = np.zeros(M); b = 0.0
    n = len(y)
    for _ in range(ITERS):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) / n
        w -= LR * (Z.T @ g + L2 * w)
        b -= LR * g.sum()
    out = struct.pack("<2i", MAGIC, M)
    out += mu.astype("<f4").tobytes() + (1.0 / sd).astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rulefeat: ./infer weights.bin in.rec N
 * Recomputes the 8 anomaly features per 64-byte record and thresholds a logistic unit. */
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

static double mean(const double *x, int a, int b) {
    double s = 0; for (int i = a; i < b; i++) s += x[i];
    return s / (b - a);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw != 8 + 4L * 3 * 8 || (wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24) != 0x31524C41) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t m; memcpy(&m, wb + 4, 4);
    if (m != 8) { fprintf(stderr, "bad weights\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *isd = mu + 8, *w = isd + 8;
    float bf; memcpy(&bf, w + 8, 4);
    double b = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[64], F[8];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) v[j] = xi[j] / 255.0 * 8.0 - 4.0;
        double f1 = 0, f4 = 0, f6 = 0;
        double d2[62], rd[60];
        for (int j = 1; j < 63; j++) {
            d2[j - 1] = v[j + 1] - 2.0 * v[j] + v[j - 1];
            double a = fabs(d2[j - 1]); if (a > f1) f1 = a;
        }
        for (int j = 2; j < 62; j++)
            rd[j - 2] = v[j] - (v[j - 2] + v[j - 1] + v[j] + v[j + 1] + v[j + 2]) / 5.0;
        double f2 = 0, f7 = 0, sr = 0;
        for (int j = 0; j < 60; j++) {
            double a = fabs(rd[j]); if (a > f2) f2 = a;
            f7 += a; sr += rd[j] * rd[j];
        }
        f7 /= 60.0;
        double f3 = 0;
        for (int t = 8; t <= 56; t += 4) {
            double a = fabs(mean(v, t, 64) - mean(v, 0, t));
            if (a > f3) f3 = a;
        }
        double mv = mean(v, 0, 64);
        for (int j = 0; j < 64; j++) f4 += (v[j] - mv) * (v[j] - mv);
        f4 = sqrt(f4 / 64.0);
        double sd2 = 0, md2 = 0;
        for (int j = 0; j < 62; j++) md2 += d2[j];
        md2 /= 62.0;
        for (int j = 0; j < 62; j++) sd2 += (d2[j] - md2) * (d2[j] - md2);
        sd2 = sqrt(sd2 / 62.0);
        for (int j = 1; j < 64; j++) {
            double a = fabs(v[j] - v[j - 1]); if (a > f6) f6 = a;
        }
        double f8 = fabs(mean(v, 48, 64) - mean(v, 0, 16));
        F[0] = f1; F[1] = f2; F[2] = f3; F[3] = f4;
        F[4] = sd2 / (f4 + 1e-9); F[5] = f6; F[6] = f7; F[7] = f8;
        double s = b;
        for (int j = 0; j < 8; j++) s += (double)w[j] * ((F[j] - (double)mu[j]) * (double)isd[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```