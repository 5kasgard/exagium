```hypothesis
Family: label-featlin — hand-crafted signal features (raw samples, first/second differences in exact integer arithmetic, plus mean, median, max deviation from median, mean absolute deviation) fed to a weighted L2 logistic regression.
Why: the three injected anomaly types are each captured exactly by these cheap features — spikes by maxdev, level shifts by mean/med, frequency changes by second differences — so a linear model on standardized exact features should beat a linear model on raw z-scored bytes (label-linear), which must learn the differencing itself. All features are computed identically (exact double arithmetic on integers) in train.py and infer.c, so the trained weights transfer losslessly. Cost is ~190 multiply-adds per item, comparable to label-linear's 64 lookups.
Failure mode: if dev accuracy is <= label-linear's or not clearly above the 0.895 majority floor, the feature set is not capturing the anomaly types and the family should be dropped.
```

```python
"""label-featlin: exact signal-feature logistic regression for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per 64-byte window (all exact doubles on integer data, identical in infer.c):
  64 raw samples, 63 first differences, 62 second differences, mean, median,
  max |x - median|, mean |x - median|.  Standardized with train mu/sd (float64),
  then class-weighted L2 logistic regression trained full-batch with Adam.
Weights: int32 magic 0x46454131, F, C; float64 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

SEED, ITERS, LR, L2 = 1, 1500, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n, d) uint8.  All arithmetic exact in float64.
    x = X.astype(np.float64)
    d = X.shape[1]
    cols = [x]
    if d >= 2:
        cols.append(np.diff(X.astype(np.int32), axis=1).astype(np.float64))
    if d >= 3:
        cols.append((X[:, 2:] - 2 * X[:, 1:-1].astype(np.int32) + X[:, :-2].astype(np.int32)).astype(np.float64))
    srt = np.sort(x, axis=1)
    med = (srt[:, (d - 1) // 2] + srt[:, d // 2]) / 2.0
    mean = X.sum(axis=1, dtype=np.int64).astype(np.float64) / d
    dev = np.abs(x - med[:, None])
    maxdev = dev.max(axis=1)
    mad = dev.sum(axis=1) / d  # exact: multiples of 0.5, sums exact in float64
    cols += [mean[:, None], med[:, None], maxdev[:, None], mad[:, None]]
    return np.concatenate(cols, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    n, f = F.shape
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = (F - mu) / sd
    cw = np.array([n / (C * max(1, (y == c).sum())) for c in range(C)])
    wY = cw[y][:, None]
    rng = np.random.default_rng(SEED)
    W = np.zeros((f, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.eye(C)[y]
    for t in range(1, ITERS + 1):
        S = Z @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = ((P - Y) * wY) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(axis=0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-12)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-12)
    out = struct.pack("<4i", 0x46454131, f, X.shape[1], C)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W.astype("<f8").tobytes() + b.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlin inference: ./infer weights.bin in.rec N
 * Recomputes the exact signal features (see train.py) per d-byte record in double
 * precision, standardizes, and picks the argmax class (first max wins).
 * Weights: int32 magic 0x46454131, F, d, C; float64 mu[F], sd[F], W[F][C], b[C]. */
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

static int cmp_u8(const void *a, const void *b) {
    return *(const unsigned char *)a - *(const unsigned char *)b;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "FAE1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t F = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t d = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    int32_t C = wb[12] | wb[13] << 8 | wb[14] << 16 | (int32_t)wb[15] << 24;
    long need = 16 + 8L * (2L * F + (long)F * C + C);
    if (F < 1 || C < 1 || C > 256 || d < 1 || nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 16), *sd = mu + F;
    const double *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char *xs = malloc(d ? d : 1);
    double *z = malloc(sizeof(double) * (F > 0 ? F : 1));
    double *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(xs, xi, d);
        long f = 0;
        for (int t = 0; t < d; t++) z[f++] = (double)xi[t];
        for (int t = 0; t + 1 < d; t++) z[f++] = (double)((int)xi[t + 1] - (int)xi[t]);
        for (int t = 0; t + 2 < d; t++)
            z[f++] = (double)((int)xi[t + 2] - 2 * (int)xi[t + 1] + (int)xi[t]);
        long sum = 0;
        for (int t = 0; t < d; t++) sum += xi[t];
        qsort(xs, d, 1, cmp_u8);
        double med = (d % 2) ? (double)xs[d / 2] : ((double)xs[d / 2 - 1] + (double)xs[d / 2]) / 2.0;
        double mean = (double)sum / d;
        double maxdev = 0.0, madsum = 0.0;
        for (int t = 0; t < d; t++) {
            double a = (double)xi[t] - med;
            if (a < 0) a = -a;
            if (a > maxdev) maxdev = a;
            madsum += a;
        }
        z[f++] = mean; z[f++] = med; z[f++] = maxdev; z[f++] = madsum / d;
        if (f != F) { fprintf(stderr, "feature count mismatch\n"); return 3; }
        for (int u = 0; u < F; u++) z[u] = (z[u] - mu[u]) / sd[u];
        for (int c = 0; c < C; c++) {
            double sc = b[c];
            for (int u = 0; u < F; u++) sc += z[u] * W[(long)u * C + c];
            s[c] = sc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```