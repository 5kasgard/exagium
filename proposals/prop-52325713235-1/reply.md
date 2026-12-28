```hypothesis
Family: label-resid — a residual-feature linear model. Instead of learning only from raw byte tables (label-linear), it adds 11 cheap, robust per-window statistics computed from an integer 5-point running-median residual: max/count of large residuals, mean |residual|, max/count of large second differences, max sliding 8-vs-8 level shift, delta std, delta range and count of large first differences. Spikes, level shifts and frequency changes each move a specific subset of these features strongly, while the per-byte tables keep the sinusoid-shape information label-linear already had, so a logistic model on (tables + standardized features) should beat label-linear at similar or lower inference cost (O(d) adds + O(d) integer stats per item). If dev accuracy does not exceed label-linear's (e.g. because the median window is too short/long for the injected anomalies, or tables already capture everything), that result refutes the hypothesis.
```

```python
"""label-resid: residual-feature linear model for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no rng, stdlib+numpy)
Per-byte weight tables over raw bytes (like label-linear) plus a linear layer over 11 robust
residual/statistics features: 5-point running-median residual (max, counts >=3/6/10, mean),
second differences (max, count >=8), max sliding 8-vs-8 level shift, delta std, delta range,
count |delta|>=10. Full-batch Adam logistic regression, fixed iterations.
weights.bin: int32 magic 0x52455331, d, M, C; float32 T[d][256][C], S[M][C], mu[M], sd[M]."""
import json, struct, sys

import numpy as np

MAGIC = 0x52455331
MEDK = 2          # median of 2*MEDK+1 = 5 samples
ITERS, LR, L2 = 1500, 0.05, 1e-4


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    X = X.astype(np.int64)
    n, d = X.shape
    Xp = np.pad(X, ((0, 0), (MEDK, MEDK)), mode="edge")
    win = np.sort(np.stack([Xp[:, k:k + d] for k in range(2 * MEDK + 1)]), axis=0)
    ar = np.abs(X - win[MEDK])
    d1 = np.diff(X, axis=1)
    d2 = np.diff(X, 2, axis=1)
    P = np.zeros((n, d + 1), np.int64)
    P[:, 1:] = np.cumsum(X, axis=1)
    i = np.arange(8, d - 7)
    if len(i):
        shift = np.abs((P[:, i + 8] - P[:, i]) - (P[:, i] - P[:, i - 8])) / 8.0
        smax = shift.max(1)
    else:
        smax = np.zeros(n)
    return np.stack([
        ar.max(1).astype(float),
        (ar >= 3).sum(1).astype(float),
        (ar >= 6).sum(1).astype(float),
        (ar >= 10).sum(1).astype(float),
        ar.sum(1) / float(d),
        np.abs(d2).max(1).astype(float),
        (np.abs(d2) >= 8).sum(1).astype(float),
        smax,
        np.sqrt((d1.astype(float) ** 2).mean(1)),
        (d1.max(1) - d1.min(1)).astype(float),
        (np.abs(d1) >= 10).sum(1).astype(float),
    ], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], np.int64)
    n = len(X)
    F = features(X)
    M = F.shape[1]
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Fz = ((F - mu) / sd)
    T = np.zeros((d, 256, C))
    S = np.zeros((M, C))
    params = [T, S]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    for t in range(1, ITERS + 1):
        logits = T[:, X, :].sum(0) + Fz @ S
        logits -= logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gT = np.empty_like(T)
        for j in range(d):
            for c in range(C):
                gT[j, :, c] = np.bincount(X[:, j], weights=G[:, c], minlength=256)
        gS = Fz.T @ G
        grads = [gT + L2 * T, gS + L2 * S]
        for pi in range(2):
            m[pi] *= 0.9; m[pi] += 0.1 * grads[pi]
            v[pi] *= 0.999; v[pi] += 0.001 * grads[pi] ** 2
            params[pi] -= LR * (m[pi] / (1 - 0.9 ** t)) / (np.sqrt(v[pi] / (1 - 0.999 ** t)) + 1e-8)
    T, S = params
    out = (struct.pack("<4i", MAGIC, d, M, C)
           + T.astype("<f4").tobytes() + S.astype("<f4").tobytes()
           + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid infer: ./infer weights.bin in.rec N
 * Score = sum_j T[j][x_j][c] + sum_m S[m][c] * (f[m]-mu[m])/sd[m]; argmax (first max wins).
 * Weights: int32 magic 0x52455331, d, M, C; float32 T[d][256][C], S[M][C], mu[M], sd[M]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXM 64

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

static int cmp_int(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x52455331) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], M = hd[2], C = hd[3];
    if (d < 1 || d > 65536 || C < 1 || C > 256 || M < 1 || M > MAXM ||
        nw != 16 + 4L * ((long)d * 256 * C + (long)M * C + 2L * M)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4);
    const float *S = T + (long)d * 256 * C;
    const float *mu = S + (long)M * C, *sd = mu + M;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char *rec = malloc(d);
    double *f = malloc(sizeof(double) * M);
    int win[5];
    long *P = malloc(sizeof(long) * (d + 1));
    double *sc = malloc(sizeof(double) * C);
    P[0] = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(rec, xi, d);
        for (int j = 0; j < d; j++) P[j + 1] = P[j] + rec[j];
        double ar_max = 0, ar_sum = 0, d2max = 0, dstd = 0, shiftmax = 0;
        long c3 = 0, c6 = 0, c10 = 0, c2 = 0, cd1 = 0;
        int d1max = -128, d1min = 127;
        for (int j = 0; j < d; j++) {
            for (int w = -2, q = 0; w <= 2; w++, q++) {
                int idx = j + w;
                if (idx < 0) idx = 0;
                if (idx > d - 1) idx = d - 1;
                win[q] = rec[idx];
            }
            qsort(win, 5, sizeof(int), cmp_int);
            int a = rec[j] - win[2];
            if (a < 0) a = -a;
            if (a > ar_max) ar_max = a;
            if (a >= 3) c3++;
            if (a >= 6) c6++;
            if (a >= 10) c10++;
            ar_sum += a;
        }
        for (int j = 0; j + 2 < d; j++) {
            int s2 = rec[j + 2] - 2 * rec[j + 1] + rec[j];
            if (s2 < 0) s2 = -s2;
            if (s2 > d2max) d2max = s2;
            if (s2 >= 8) c2++;
        }
        for (int j = 0; j + 1 < d; j++) {
            int dd = rec[j + 1] - rec[j];
            if (dd > d1max) d1max = dd;
            if (dd < d1min) d1min = dd;
            if (dd >= 10 || dd <= -10) cd1++;
            dstd += (double)dd * dd;
        }
        dstd = sqrt(dstd / (d - 1));
        for (int j = 8; j + 8 <= d; j++) {
            double sh = (double)((P[j + 8] - P[j]) - (P[j] - P[j - 8]));
            if (sh < 0) sh = -sh;
            sh /= 8.0;
            if (sh > shiftmax) shiftmax = sh;
        }
        f[0] = ar_max; f[1] = c3; f[2] = c6; f[3] = c10; f[4] = ar_sum / d;
        f[5] = d2max; f[6] = c2; f[7] = shiftmax; f[8] = dstd;
        f[9] = d1max - d1min; f[10] = cd1;
        for (int c = 0; c < C; c++) {
            double s = 0;
            for (int m = 0; m < M; m++) {
                double z = f[m] - mu[m];
                s += S[(long)m * C + c] * (sd[m] != 0.0f ? z / sd[m] : z);
            }
            for (int j = 0; j < d; j++) s += T[((long)j * 256 + rec[j]) * C + c];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```