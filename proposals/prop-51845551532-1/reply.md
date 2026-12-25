```hypothesis
Family: label-statdet — a fixed, interpretable feature extractor for anomaly windows plus a linear classifier.
Instead of learning per-byte tables, we compute 8 robust window statistics chosen for the three anomaly
types in the card: (1,2) max/mean absolute residual from a rolling median(5) — catches ±8 sd spikes;
(3) half-mean difference and (4) max jump of rolling mean(8) — catches +6 sd level shifts;
(5-8) first/second-difference statistics — frequency changes raise high-frequency energy.
Features are z-scored by train median/IQR, then a class-balanced logistic regression is trained.
Why: the anomalies are large, structured departures from a smooth noisy sinusoid, so 8 targeted scalars
should separate classes far better than 64 per-byte linear terms; inference is ~8 features vs a 64x2
table lookup, so cost per item should also drop. Falsification: if dev accuracy of statdet is at or
below label-linear's dev accuracy, the feature set misses the anomaly geometry and the family fails.
```

```python
"""label-statdet: robust window statistics + class-balanced logistic regression for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (per 64-byte window, values = raw bytes): rolling median(5) with clamped edges; residual r = x - med;
f1 = max|r|/sd, f2 = mean|r|/sd, f3 = |mean(h1)-mean(h2)|/sd, f4 = max|rm8[j+8]-rm8[j]|/sd (rm8 = rolling
mean(8), clamped edges), f5 = max|dx|/sd, f6 = std(dx)/sd, f7 = mean|d2x|/sd, f8 = max|d2x|/sd.
Features z-scored by train median / IQR. Weights: int32 magic 0x54445453, F, C, 0; float32 med[F], scale[F],
W[C][F], b[C]. infer.c recomputes the identical features."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import json, struct, sys

import numpy as np

MAGIC = 0x54445453  # "STDT"
EPOCHS, LR, L2, SEED = 500, 0.5, 1e-3, 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64)
    n, d = x.shape
    # rolling median width 5, clamped edge indices (must match infer.c exactly)
    base5 = np.clip(np.arange(d)[:, None] + np.arange(-2, 3)[None, :], 0, d - 1)
    med = np.sort(x[:, base5], axis=2)[:, :, 2]
    r = x - med
    sd = x.std(axis=1, keepdims=True)
    sd = np.where(sd > 1e-12, sd, 1.0)
    f = [np.abs(r).max(axis=1)[:, None] / sd, np.abs(r).mean(axis=1)[:, None] / sd]
    h = d // 2
    f.append(np.abs(x[:, :h].mean(axis=1) - x[:, d - h:].mean(axis=1))[:, None] / sd)
    base8 = np.clip(np.arange(d)[:, None] + np.arange(-3, 5)[None, :], 0, d - 1)
    rm = x[:, base8].mean(axis=2)
    if d >= 16:
        f.append(np.abs(rm[:, 8:] - rm[:, :-8]).max(axis=1)[:, None] / sd)
    else:
        f.append(np.zeros((n, 1)))
    for order in (1, 2):
        dx = np.diff(x, order, axis=1) if d > order else np.zeros((n, 0))
        if dx.shape[1] == 0:
            f += [np.zeros((n, 1)), np.zeros((n, 1))]
        else:
            s = dx.std(axis=1)
            s = np.where(s > 1e-12, s, 0.0)
            f += [np.abs(dx).max(axis=1)[:, None] / sd,
                  (s / sd[:, 0])[:, None]]
    return np.concatenate(f, axis=1)  # (n, 8)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    nf = F.shape[1]
    med = np.median(F, axis=0)
    q75, q25 = np.percentile(F, [75, 25], axis=0)
    sc = q75 - q25
    sc = np.where(sc > 1e-9, sc, 1.0)
    Z = (F - med) / sc
    n = len(y)
    pos = max(1, int((y == 1).sum()))
    w = np.where(y == 1, n / (2.0 * pos), n / (2.0 * max(1, n - pos)))
    ws = w.sum()
    W = np.zeros((nf, C))
    b = np.zeros(C)
    rows = np.arange(n)
    for _ in range(EPOCHS):
        s = Z @ W + b
        s -= s.max(axis=1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(axis=1, keepdims=True)
        P[rows, y] -= 1.0
        P *= w[:, None]
        P /= ws
        gW = Z.T @ P + L2 * W
        gb = P.sum(axis=0)
        W -= LR * gW
        b -= LR * gb
    out = struct.pack("<4i", MAGIC, nf, C, 0)
    out += med.astype("<f4").tobytes() + sc.astype("<f4").tobytes()
    out += W.T.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-statdet: ./infer weights.bin in.rec N
 * Recomputes the 8 robust window features of train.py in double, z-scores with stored median/scale,
 * takes the argmax class (first max wins). Output: one byte per record, the class index.
 * Weights: int32 magic 0x54445453, F, C, 0; float32 med[F], scale[F], W[C][F], b[C]. */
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

static double med5(const double *x, int d, int j) {
    double w[5];
    for (int o = 0; o < 5; o++) {
        int i = j - 2 + o;
        if (i < 0) i = 0;
        if (i > d - 1) i = d - 1;
        w[o] = x[i];
    }
    for (int a = 1; a < 5; a++) { double v = w[a]; int b = a - 1;
        while (b >= 0 && w[b] > v) { w[b + 1] = w[b]; b--; } w[b + 1] = v; }
    return w[2];
}

static void features(const unsigned char *rec, int d, const double *med, const double *sc, double *z) {
    double *x = malloc(sizeof(double) * d);
    double *r = malloc(sizeof(double) * d);
    double *rm = malloc(sizeof(double) * d);
    for (int j = 0; j < d; j++) x[j] = (double)rec[j];
    double mean = 0.0;
    for (int j = 0; j < d; j++) mean += x[j];
    mean /= d;
    double var = 0.0;
    for (int j = 0; j < d; j++) var += (x[j] - mean) * (x[j] - mean);
    var /= d;
    double sd = var > 1e-24 ? sqrt(var) : 1.0;
    for (int j = 0; j < d; j++) r[j] = x[j] - med5(x, d, j);
    double f1 = 0, f2 = 0;
    for (int j = 0; j < d; j++) {
        double a = r[j] > 0 ? r[j] : -r[j];
        if (a > f1) f1 = a;
        f2 += a;
    }
    f1 /= sd; f2 /= sd;
    int h = d / 2, d2 = d - h;
    double m1 = 0, m2 = 0;
    for (int j = 0; j < h; j++) m1 += x[j];
    for (int j = d - d2; j < d; j++) m2 += x[j];
    double f3 = (m1 / h - m2 / d2) / sd;
    if (f3 < 0) f3 = -f3;
    double f4 = 0;
    if (d >= 16) {
        for (int j = 0; j < d; j++) { /* rolling mean(8), clamped edges */
            double s = 0;
            for (int o = -3; o <= 4; o++) {
                int i = j + o;
                if (i < 0) i = 0;
                if (i > d - 1) i = d - 1;
                s += x[i];
            }
            rm[j] = s / 8.0;
        }
        for (int j = 0; j + 8 < d; j++) {
            double a = rm[j + 8] - rm[j];
            if (a < 0) a = -a;
            if (a > f4) f4 = a;
        }
        f4 /= sd;
    }
    double f5 = 0, f6 = 0, f7 = 0, f8 = 0;
    if (d > 1) {
        double s1 = 0, s2 = 0, m = 0, q = 0;
        for (int j = 0; j + 1 < d; j++) {
            double dv = x[j + 1] - x[j];
            double a = dv > 0 ? dv : -dv;
            if (a > f5) f5 = a;
            s1 += a; m += dv;
        }
        m /= d - 1;
        for (int j = 0; j + 1 < d; j++) { double dv = x[j + 1] - x[j]; q += (dv - m) * (dv - m); }
        f6 = sqrt(q / (d - 1)) / sd;
        f5 /= sd;
        if (d > 2) {
            for (int j = 0; j + 2 < d; j++) {
                double dv = x[j + 2] - 2 * x[j + 1] + x[j];
                double a = dv > 0 ? dv : -dv;
                if (a > f8) f8 = a;
                s2 += a;
            }
            f7 = s2 / (d - 2) / sd;
            f8 /= sd;
        }
    }
    double f[8] = {f1, f2, f3, f4, f5, f6, f7, f8};
    for (int i = 0; i < 8; i++) z[i] = (f[i] - med[i]) / sc[i];
    free(x); free(r); free(rm);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x54445453) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 8 || C < 1 || C > 256 || nw != 16 + 4L * (2L * F + (long)C * F + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *med = (const float *)(hd + 4), *sc = med + F;
    const float *W = sc + F, *b = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *z = malloc(sizeof(double) * F);
    double *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 8 || k < 3) { /* need d = record length; card says 64 */ }
        if ((int)k < 3) { fprintf(stderr, "item %ld too short\n", i); return 3; }
        features(xi, (int)k, med, sc, z);
        for (int c = 0; c < C; c++) {
            double t = b[c];
            for (int j = 0; j < F; j++) t += W[(long)c * F + j] * z[j];
            s[c] = t;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```