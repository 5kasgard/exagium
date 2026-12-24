```hypothesis
Family: label-featlog — handcrafted anomaly-statistics features (mean, std, max-deviation, first/second
difference stats, half-mean shift, half-std log ratio, linear-trend residual, spike score
max|x[i]-(x[i-1]+x[i+1])/2|, fraction beyond 3 sd) fed to a deterministic logistic regression.
Why: the three anomaly types (spike, level shift, frequency change) are each directly captured by one
or two of these statistics, so a 13-dimensional linear model should separate them far better than a
linear model over per-byte tables, while inference is ~13 float ops instead of 64 table lookups.
It should beat label-linear on dev accuracy at much lower cost per item. If dev accuracy is at or
below label-linear's, the feature set is missing what the linear table model learned and the family fails.
Training is zero-init, full-batch Adam, fixed steps: fully deterministic, seconds of runtime.
```

```python
"""label-featlog: handcrafted anomaly features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Features (on x = byte - 128, d = 64):
 0 mean(x)                       7 mean|d2|   (second difference)
 1 std(x)                        8 max|d2|
 2 max|x-mean|                   9 max |lin-trend residual|
 3 mean|d1| (first difference)  10 frac(|x-mean| > 3 sd)
 4 max|d1|                      11 max |x[i] - (x[i-1]+x[i+1])/2| (spike)
 5 mean(x[32:])-mean(x[:32])    12 log(std2/std1 + eps) (second half / first half)
Weights file: int32 magic 0x314C4546, F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

F = 13
LR, L2, STEPS = 0.05, 1e-4, 1500


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = X.astype(np.float64)
    x = X - 128.0
    n, d = x.shape
    mean = x.mean(1)
    sd = x.std(1) + 1e-9
    xm = x - mean[:, None]
    d1 = np.diff(x, axis=1)
    d2 = np.diff(d1, axis=1)
    h1, h2 = x[:, :d // 2], x[:, d // 2:]
    i = np.arange(d, dtype=np.float64)
    ic = i - (d - 1) / 2.0
    slope = (xm * ic).sum(1) / (ic ** 2).sum()
    resid = np.abs(xm - slope[:, None] * ic).max(1)
    mid = (x[:, :-2] + x[:, 2:]) / 2.0
    spike = np.abs(x[:, 1:-1] - mid).max(1)
    sd1 = h1.std(1) + 1e-9
    sd2 = h2.std(1) + 1e-9
    return np.stack([
        mean, sd, np.abs(xm).max(1),
        np.abs(d1).mean(1), np.abs(d1).max(1),
        h2.mean(1) - h1.mean(1),
        np.abs(d2).mean(1), np.abs(d2).max(1),
        resid, (np.abs(xm) > 3 * sd[:, None]).mean(1),
        spike, np.log(sd2 / sd1),
    ], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    Fv = feats(X)
    mu, sd = Fv.mean(0), Fv.std(0)
    sd[sd == 0] = 1.0
    Z = ((Fv - mu) / sd).astype(np.float64)
    n = len(Z)
    W = np.zeros((F, C))
    b = np.zeros(C)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, STEPS + 1):
        S = Z @ W + b
        S -= S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", 0x314C4546, F, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog: ./infer weights.bin in.rec N
 * Recomputes the 13 handcrafted anomaly features (see train.py) per 64-byte record, z-scores with
 * stored mu/sd, applies linear logistic scores, writes the argmax class byte per record.
 * Weights: int32 magic 0x314C4546, F, C; float32 mu[F], sd[F], W[F][C], b[C]. */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

#define D 64
#define F 13

static void features(const unsigned char *xi, double *f) {
    double x[D], mean = 0, m2 = 0;
    for (int i = 0; i < D; i++) { x[i] = (double)xi[i] - 128.0; mean += x[i]; }
    mean /= D;
    for (int i = 0; i < D; i++) m2 += (x[i] - mean) * (x[i] - mean);
    double sd = sqrt(m2 / D) + 1e-9;
    double maxdev = 0, over3 = 0;
    for (int i = 0; i < D; i++) {
        double a = fabs(x[i] - mean);
        if (a > maxdev) maxdev = a;
        if (a > 3 * sd) over3 += 1;
    }
    double mad1 = 0, maxd1 = 0, mad2 = 0, maxd2 = 0;
    for (int i = 0; i < D - 1; i++) {
        double a = fabs(x[i + 1] - x[i]);
        mad1 += a; if (a > maxd1) maxd1 = a;
    }
    mad1 /= D - 1;
    for (int i = 0; i < D - 2; i++) {
        double a = fabs(x[i + 2] - 2 * x[i + 1] + x[i]);
        mad2 += a; if (a > maxd2) maxd2 = a;
    }
    mad2 /= D - 2;
    double h1m = 0, h2m = 0, h1s = 0, h2s = 0;
    for (int i = 0; i < D / 2; i++) { h1m += x[i]; h1s += x[i] * x[i]; h2m += x[D / 2 + i]; h2s += x[D / 2 + i] * x[D / 2 + i]; }
    h1m /= D / 2; h2m /= D / 2;
    h1s = sqrt(h1s / (D / 2) - h1m * h1m) + 1e-9;
    h2s = sqrt(h2s / (D / 2) - h2m * h2m) + 1e-9;
    double ic = (D - 1) / 2.0, denom = 0, num = 0;
    for (int i = 0; i < D; i++) { double c = i - ic; denom += c * c; num += c * (x[i] - mean); }
    double slope = num / denom;
    double maxres = 0;
    for (int i = 0; i < D; i++) {
        double r = fabs(x[i] - mean - slope * (i - ic));
        if (r > maxres) maxres = r;
    }
    double spike = 0;
    for (int i = 1; i < D - 1; i++) {
        double s = fabs(x[i] - (x[i - 1] + x[i + 1]) / 2.0);
        if (s > spike) spike = s;
    }
    f[0] = mean; f[1] = sd; f[2] = maxdev; f[3] = mad1; f[4] = maxd1;
    f[5] = h2m - h1m; f[6] = mad2; f[7] = maxd2; f[8] = maxres;
    f[9] = over3 / D; f[10] = spike; f[11] = log(h2s / h1s); f[12] = 0.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x314C4546) { fprintf(stderr, "bad weights\n"); return 3; }
    int f_n = hd[1], C = hd[2];
    if (f_n != F || C < 1 || C > 256 ||
        nw != 12 + 4L * (2L * f_n + (long)f_n * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 3), *sd = mu + f_n;
    const float *W = sd + f_n, *b = W + (long)f_n * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best = 0;
    double f[F];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        const unsigned char *r = x + pos + 4; pos += 4 + k;
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(r, f);
        double sc[256];
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++) s += ((f[j] - mu[j]) / sd[j]) * W[(long)j * C + c];
            sc[c] = s;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```