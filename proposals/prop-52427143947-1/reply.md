```hypothesis
Family: label-anofeat — handcrafted time-series anomaly features (std, diff-std, max second difference, deviation from 5-sample median filter, half-window mean shift, max sliding-8 block mean deviation, high/low frequency energy ratio, max residual from a 4-sample local mean, mean |diff|, global mean) + class-weighted multinomial logistic regression on z-scored features.
Why: the three injected anomaly types (spike, level shift, frequency change) each leave a distinct signature exactly captured by one or two of these features; a linear model on them should beat learned-byte-table models (label-linear) because the discriminative statistic is computed explicitly instead of being learned from 64 raw bytes. Cost is tiny (a few hundred flops per item), so it should sit far below label-linear on the cost axis at comparable or better accuracy.
Falsified if: dev accuracy <= label-linear's or exceeds ~1.5x its ns/item.
```

```python
"""Anomaly-feature logistic family (label-anofeat).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1)
Ten handcrafted time-series features per 64-byte window, z-scored, class-weighted softmax
regression trained with full-batch Adam. Bias for class 1 is tuned on the card's tuning
split (last 20% of train.in, file order) with a model fit on the first 80%, then the
final model is refit on all of train.in and the tuned bias shift is applied.
Weights format: int32 magic 0x31464E41, d, F, C; float32 mu[F], sd[F], W[C*F] (row-major C),
b[C]. infer.c recomputes the same features in double precision.
"""
import json, struct, sys

import numpy as np

SEED, ITERS, LR, L2 = 1, 3000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = x.shape
    mean = x.mean(1)
    xc = x - mean[:, None]
    std = np.sqrt((xc ** 2).mean(1))
    dx = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    f = []
    f.append(std)
    f.append(np.sqrt((dx ** 2).mean(1)))
    f.append(np.abs(d2).max(1))
    pad = np.pad(x, ((0, 0), (2, 2)), mode="edge")
    med = np.median(np.stack([pad[:, i:i + d] for i in range(5)]), axis=0)
    f.append(np.abs(x - med).max(1))
    f.append(np.abs(x[:, :d // 2].mean(1) - x[:, d // 2:].mean(1)))
    cs = np.cumsum(np.concatenate([np.zeros((n, 1)), x], axis=1), axis=1)
    blocks = (cs[:, 8:] - cs[:, :-8]) / 8.0
    f.append(np.abs(blocks - mean[:, None]).max(1))
    f.append((dx ** 2).mean(1) / (std ** 2 + 1e-6))
    lm = np.stack([x[:, i - 4:i].mean(1) for i in range(4, d)], axis=1)
    f.append(np.abs(x[:, 4:] - lm).max(1))
    f.append(np.abs(dx).mean(1))
    f.append(mean)
    return np.stack(f, axis=1)


def fit(Z, y, iters=ITERS):
    n, F = Z.shape
    C = 2
    Y = np.eye(C)[y]
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    w = n / (2.0 * np.maximum(cnt, 1.0))
    wc = w[y]
    W = np.zeros((F, C)); b = np.zeros(C)
    m = np.zeros_like(W); v = np.zeros_like(W); mb = np.zeros(C); vb = np.zeros(C)
    for t in range(1, iters + 1):
        s = Z @ W + b
        s -= s.max(1, keepdims=True)
        P = np.exp(s); P /= P.sum(1, keepdims=True)
        G = (P - Y) * wc[:, None] / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        m = 0.9 * m + 0.1 * gW; v = 0.999 * v + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    F = features(X[:1]).shape[1]
    mu = features(X).mean(0)
    sd = features(X).std(0); sd[sd == 0] = 1.0

    # tuning split: last 20% of train.in in file order
    ns = int(n * 0.8)
    Zf = (features(X[:ns]) - mu) / sd
    Zt = (features(X[ns:]) - mu) / sd
    W, b = fit(Zf, y[:ns])
    marg = Zt @ (W[:, 1] - W[:, 0]) + (b[1] - b[0])
    best_delta, best_acc = 0.0, -1.0
    for delta in np.arange(-2.0, 2.0001, 0.05):
        acc = ((marg + delta) > 0).astype(np.int64).sum() + (y[ns:] == 0).sum() - ((marg + delta) <= 0).astype(np.int64).sum()
        acc = float(((marg + delta > 0) == (y[ns:] == 1)).mean())
        if acc > best_acc:
            best_acc, best_delta = acc, float(delta)

    Z = (features(X) - mu) / sd
    W, b = fit(Z, y)
    b[1] += best_delta

    out = struct.pack("<4i", 0x31464E41, d, F, 2)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.T.astype("<f4").tobytes()  # row-major C x F
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Anomaly-feature logistic family: ./infer weights.bin in.rec N
 * Recomputes the ten handcrafted features in double precision, z-scores them with the
 * stored statistics, and emits the argmax class (first max wins). One output byte per
 * input record. Weights format: see train.py. */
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

static double median5(double *a) { /* insertion sort of 5, return middle */
    for (int i = 1; i < 5; i++) { double v = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; j--; } a[j + 1] = v; }
    return a[2];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "ANF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t F = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    int32_t C = wb[12] | wb[13] << 8 | wb[14] << 16 | (int32_t)wb[15] << 24;
    if (d < 16 || d > 4096 || F != 10 || C != 2 ||
        nw != 16L + 4L * (2L * F + (long)C * F + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + F;
    const float *W  = sd + F;   /* C x F row-major */
    const float *b  = W + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double xx[4096], buf[5];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *r = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double mean = 0.0;
        for (int j = 0; j < d; j++) { xx[j] = r[j] * (8.0 / 255.0) - 4.0; mean += xx[j]; }
        mean /= d;
        double ss = 0.0, sdx = 0.0, sddx = 0.0, maxd2 = 0.0, maxmed = 0.0;
        for (int j = 0; j < d; j++) { double e = xx[j] - mean; ss += e * e; }
        double std = sqrt(ss / d);
        for (int j = 0; j + 1 < d; j++) {
            double dx = xx[j + 1] - xx[j];
            sdx += dx * dx; sddx += fabs(dx);
            if (j + 2 < d) { double a2 = fabs(xx[j + 2] - 2.0 * xx[j + 1] + xx[j]); if (a2 > maxd2) maxd2 = a2; }
        }
        int nd = d - 1;
        double dstd = sqrt(sdx / nd), mad = sddx / nd;
        for (int j = 0; j < d; j++) {
            int a = j - 2 < 0 ? 0 : j - 2, e = j + 2 > d - 1 ? d - 1 : j + 2;
            for (int t = a; t <= e; t++) buf[t - a] = xx[t];
            double m = median5(buf);
            double dv = fabs(xx[j] - m); if (dv > maxmed) maxmed = dv;
        }
        double half = 0.0;
        { double m1 = 0, m2 = 0; int h = d / 2;
          for (int j = 0; j < h; j++) m1 += xx[j];
          for (int j = h; j < d; j++) m2 += xx[j];
          half = fabs(m1 / h - m2 / (d - h)); }
        double maxblk = 0.0;
        for (int j = 0; j + 8 <= d; j++) {
            double s = 0; for (int t = j; t < j + 8; t++) s += xx[t];
            double dv = fabs(s / 8.0 - mean); if (dv > maxblk) maxblk = dv;
        }
        double maxloc = 0.0;
        for (int j = 4; j < d; j++) {
            double s = 0; for (int t = j - 4; t < j; t++) s += xx[t];
            double dv = fabs(xx[j] - s / 4.0); if (dv > maxloc) maxloc = dv;
        }
        double hf = (std * std > 1e-6) ? sdx / nd / (std * std + 1e-6) : sdx / nd / 1e-6;
        double f[10] = {std, dstd, maxd2, maxmed, half, maxblk, hf, maxloc, mad, mean};
        double sc[2];
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++) {
                double z = (f[j] - mu[j]) / (sd[j] != 0.0f ? sd[j] : 1.0f);
                s += W[(long)c * F + j] * z;
            }
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```