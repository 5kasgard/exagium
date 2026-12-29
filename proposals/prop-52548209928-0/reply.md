```hypothesis
Family: label-handstat — a hand-crafted statistic feature extractor (per-window: mean, std, median-deviation, first/second difference stats, best split-point mean shift) followed by a multinomial logistic regression on those ~9 features, trained with deterministic full-batch Adam.
Why: anomalies here are injected spikes (huge second difference), level shifts (split-mean jump), and frequency changes (elevated first-difference energy). A plain table-linear on raw bytes must learn these shapes from data; explicit statistics capture each mechanism directly, so a tiny well-conditioned model should beat linear accuracy at far lower inference cost (O(d) arithmetic, no 256-entry tables).
Failure mode: if dev accuracy <= label-linear's or notably below ~0.95 (majority floor 0.895), the statistics are missing the anomaly shapes and the family does not work.
```
```python
"""label-handstat: hand-crafted window statistics + multinomial logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed-free full-batch Adam)
Features (all computed identically in infer.c):
  0 mean(y)                  5 mean|d1|
  1 std(y)+1e-9              6 max|d1|
  2 max|y - median(y)|       7 max|d2|
  3 max(y - median(y))       8 max over split s=16..48 of |mean(y[:s]) - mean(y[s:])|
  4 max(median(y) - y)
Weights file: int32 magic 0x53544131, K, C; float32 mu[K], isd[K], W[K][C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x53544131
LR, L2, ITERS = 0.05, 1e-3, 4000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    y = X.astype(np.float64) * (8.0 / 255.0) - 4.0          # decode bytes to samples
    med = np.median(y, axis=1)
    r = y - med[:, None]
    d1 = np.diff(y, axis=1)
    d2 = np.diff(y, 2, axis=1)
    cs = np.cumsum(y, axis=1)
    tot = cs[:, -1:]
    idx = np.arange(16, 49)
    left = cs[:, idx - 1] / idx
    right = (tot - cs[:, idx - 1]) / (64 - idx)
    split = np.abs(left - right).max(axis=1)
    return np.stack([
        y.mean(axis=1), y.std(axis=1) + 1e-9,
        np.abs(r).max(axis=1), r.max(axis=1), -r.min(axis=1),
        np.abs(d1).mean(axis=1), np.abs(d1).max(axis=1), np.abs(d2).max(axis=1),
        split,
    ], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    n, K = F.shape
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = (F - mu) / sd
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((K, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, ITERS + 1):
        S = Z @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        g = (P - Y) / n
        gW = Z.T @ g + L2 * W
        gb = g.sum(axis=0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, K, C)
    out += mu.astype("<f4").tobytes() + (1.0 / sd).astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-handstat: ./infer weights.bin in.rec N
 * Recomputes the 9 window statistics (matching train.py) and applies a linear model.
 * Weights: int32 magic, K, C; float32 mu[K], isd[K], W[K][C], b[C]. Output: one byte per item. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x53544131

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

#define K 9
#define D 64

static void features(const unsigned char *xb, double *f) {
    double y[D], srt[D], cs[D + 1];
    cs[0] = 0.0;
    for (int i = 0; i < D; i++) {
        y[i] = (double)xb[i] * (8.0 / 255.0) - 4.0;
        srt[i] = y[i];
        cs[i + 1] = cs[i] + y[i];
    }
    qsort(srt, D, sizeof(double), cmpd);
    double med = 0.5 * (srt[D / 2 - 1] + srt[D / 2]);       /* np.median of 64 */
    double mean = cs[D] / D, m2 = 0.0;
    double a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    for (int i = 0; i < D; i++) {
        double r = y[i] - med, d = y[i] - mean;
        m2 += d * d;
        if (fabs(r) > a2) a2 = fabs(r);
        if (r > a3) a3 = r;
        if (-r > a4) a4 = -r;
    }
    m2 = sqrt(m2 / D) + 1e-9;
    for (int i = 0; i + 1 < D; i++) {
        double d1 = y[i + 1] - y[i];
        if (fabs(d1) > a5) a5 = fabs(d1);
        if (fabs(d1) > a6) a6 = fabs(d1);
    }
    for (int i = 0; i + 2 < D; i++) {
        double d2 = y[i + 2] - 2.0 * y[i + 1] + y[i];
        if (fabs(d2) > a7) a7 = fabs(d2);
    }
    double sp = 0.0, tot = cs[D];
    for (int s = 16; s <= 48; s++) {
        double l = cs[s] / s, r = (tot - cs[s]) / (D - s);
        if (fabs(l - r) > sp) sp = fabs(l - r);
    }
    f[0] = mean; f[1] = m2; f[2] = a2; f[3] = a3; f[4] = a4;
    f[5] = a5; f[6] = a6; f[7] = a7; f[8] = sp;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != (MAGIC & 255) || wb[1] != (MAGIC >> 8 & 255) ||
        wb[2] != (MAGIC >> 16 & 255) || wb[3] != (MAGIC >> 24 & 255)) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t k32, c32;
    memcpy(&k32, wb + 4, 4); memcpy(&c32, wb + 8, 4);
    int Kk = k32, C = c32;
    if (Kk < 1 || Kk > 4096 || C < 1 || C > 256 || nw != 12 + 4L * (2 * Kk + (long)Kk * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *isd = mu + Kk, *W = isd + Kk, *b = W + (long)Kk * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[K];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        int best = 0;
        double bs = -1e300;
        for (int c = 0; c < C; c++) {
            double s = (double)b[c];
            for (int j = 0; j < Kk; j++) s += (double)W[(long)j * C + c] * ((f[j] - (double)mu[j]) * (double)isd[j]);
            if (s > bs) { bs = s; best = c; }
        }
        unsigned char ob = (unsigned char)best;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&ob, 1, 1, stdout);
    }
    return 0;
}
```