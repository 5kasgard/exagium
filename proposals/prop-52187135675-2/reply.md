```hypothesis
Family: featlog2 — a fixed temporal feature extractor + standardized L2 logistic regression.
The anomalies are defined in time (single spike, level shift, frequency change), so features that
measure exactly those phenomena should separate classes far better than raw-byte linear tables:
decoded samples, first/second differences, max |x - mean| (spike), max split-point mean difference
via prefix sums (level shift), and Goertzel powers at k=1..8 plus a high/low frequency energy ratio
(frequency change). Linear model on ~206 features, full-batch Adam, deterministic, seed 1.
Cost should be far below label-linear's argmax-table scan (~1-2k instr/item) since features are O(d)
and the classifier is one dot product. It should beat label-linear's ~0.96 and approach the 0.98
feat-mlp front. If dev accuracy lands at or below the linear baseline (~0.96), the hypothesis
(these features carry the discriminative signal) is refuted.
```

```python
"""featlog2: temporal anomaly features + standardized L2 logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per 64-byte window: decoded samples x = b*8/255 - 4, first differences (63), second
differences (62), Goertzel powers at k=1..8, and 9 stats: mean, std, mean|dx|, max|dx|, std(dx),
max|d2|, max|x-mean|, max split-point mean difference, log(high-freq / low-freq energy).
Weights file: int32 magic 0x41464C31, F, C=2; float32 mu[F], sd[F], W[2][F], B[2] (row0 = -w,-b)."""
import json, struct, sys

import numpy as np

SEED, LR, L2, STEPS = 1, 0.05, 1e-3, 600


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Xb):
    x = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, T = x.shape
    dx = np.diff(x, axis=1)
    d2 = np.diff(dx, axis=1)
    cs = np.cumsum(x, axis=1)
    idx = np.arange(T - 1)
    m1 = cs[:, :-1] / (idx + 1.0)
    m2 = (cs[:, -1][:, None] - cs[:, :-1]) / (T - 1 - idx)
    split = np.abs(m1 - m2).max(axis=1)
    xm = x.mean(axis=1)
    dev = np.abs(x - xm[:, None]).max(axis=1)
    t = np.arange(T)
    P = np.empty((n, 8))
    for k in range(1, 9):
        c = np.cos(2 * np.pi * k * t / T)
        s = np.sin(2 * np.pi * k * t / T)
        P[:, k - 1] = (x @ c) ** 2 + (x @ s) ** 2
    ratio = np.log((P[:, 2:].sum(1) + 1e-9) / (P[:, :2].sum(1) + 1e-9))
    stats = np.stack([xm, x.std(1), np.abs(dx).mean(1), np.abs(dx).max(1),
                      dx.std(1), np.abs(d2).max(1), dev, split, ratio], axis=1)
    return np.concatenate([x, dx, d2, P, stats], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    Z = feats(X)
    F = Z.shape[1]
    mu = Z.mean(0)
    sd = Z.std(0)
    sd[sd < 1e-8] = 1.0
    Zs = (Z - mu) / sd
    n = Zs.shape[0]
    w = np.zeros(F)
    b = 0.0
    m = np.zeros(F)
    v = np.zeros(F)
    mb = vb = 0.0
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-(Zs @ w + b)))
        gw = Zs.T @ (p - y) / n + L2 * w
        gb = (p - y).mean()
        m = 0.9 * m + 0.1 * gw
        v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    W = np.stack([-w, w])
    B = np.array([-b, b])
    out = struct.pack("<3i", 0x41464C31, F, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + B.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* featlog2: ./infer weights.bin in.rec N — temporal features + standardized linear scorer.
 * Weights format (see train.py): int32 magic 0x41464C31, F, C; float32 mu[F], sd[F], W[2][F], B[2].
 * Output record is one byte: the argmax class (ties: class 0). Exits 3 on bad weights/input. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NP 8
#define NSTAT 9
#define F (D + (D - 1) + (D - 2) + NP + NSTAT)

static const double PI = 3.14159265358979323846;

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

static void features(const unsigned char *b, double *f) {
    double x[D], dx[D - 1], d2[D - 2], cs[D], P[NP];
    for (int i = 0; i < D; i++) {
        x[i] = b[i] * (8.0 / 255.0) - 4.0;
        cs[i] = i ? cs[i - 1] + x[i] : x[0];
    }
    for (int i = 0; i < D - 1; i++) dx[i] = x[i + 1] - x[i];
    for (int i = 0; i < D - 2; i++) d2[i] = dx[i + 1] - dx[i];
    int o = 0;
    for (int i = 0; i < D; i++) f[o++] = x[i];
    for (int i = 0; i < D - 1; i++) f[o++] = dx[i];
    for (int i = 0; i < D - 2; i++) f[o++] = d2[i];
    for (int k = 1; k <= NP; k++) {
        double c = 0.0, s = 0.0;
        for (int t = 0; t < D; t++) {
            double a = 2.0 * PI * k * t / D;
            c += x[t] * cos(a); s += x[t] * sin(a);
        }
        P[k - 1] = c * c + s * s;
        f[o++] = P[k - 1];
    }
    double tot = cs[D - 1], mean = tot / D, var = 0.0, devmax = 0.0;
    for (int i = 0; i < D; i++) {
        double e = x[i] - mean;
        var += e * e;
        double ad = fabs(e);
        if (ad > devmax) devmax = ad;
    }
    var /= D;
    double dmean = 0.0;
    for (int i = 0; i < D - 1; i++) dmean += dx[i];
    dmean /= (D - 1);
    double adm = 0.0, mxadx = 0.0, sdx = 0.0;
    for (int i = 0; i < D - 1; i++) {
        double a = fabs(dx[i]);
        adm += a;
        if (a > mxadx) mxadx = a;
        sdx += (dx[i] - dmean) * (dx[i] - dmean);
    }
    adm /= (D - 1);
    sdx /= (D - 1);
    double mxd2 = 0.0;
    for (int i = 0; i < D - 2; i++) {
        double a = fabs(d2[i]);
        if (a > mxd2) mxd2 = a;
    }
    double split = 0.0;
    for (int t = 0; t < D - 1; t++) {
        double m1 = cs[t] / (t + 1.0), m2 = (tot - cs[t]) / (double)(D - 1 - t);
        double dd = fabs(m1 - m2);
        if (dd > split) split = dd;
    }
    double ratio = log((P[2] + P[3] + P[4] + P[5] + P[6] + P[7] + 1e-9) / (P[0] + P[1] + 1e-9));
    f[o++] = mean; f[o++] = sqrt(var); f[o++] = adm; f[o++] = mxadx; f[o++] = sqrt(sdx);
    f[o++] = mxd2; f[o++] = devmax; f[o++] = split; f[o++] = ratio;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t hd[3];
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(hd, wb, 12);
    if (hd[0] != 0x41464C31 || hd[1] != F || hd[2] != 2) { fprintf(stderr, "bad weights\n"); return 3; }
    if (nw != 12 + 4L * (F + F + 2L * F + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *sd = mu + F, *W = sd + F, *B = W + 2L * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[F];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        double s0 = B[0], s1 = B[1];
        for (int j = 0; j < F; j++) {
            double z = (f[j] - mu[j]) / sd[j];
            s0 += z * W[j];
            s1 += z * W[F + j];
        }
        unsigned char best = s1 > s0 ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```