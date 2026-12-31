```hypothesis
Family: label-statfeat — logistic regression on hand-crafted temporal features (decoded samples, first and second differences, residuals from a running median filter), not on raw bytes.
Why: anomalies here are injected spikes (+8 sd → huge 1st/2nd differences and median residuals), level shifts (+6 sd → one large jump) and frequency changes (sustained difference-pattern change). A linear model on raw quantized bytes must learn these derivative filters implicitly; supplying them as features gives a near-separating representation at ~1 weight per feature, so accuracy should beat label-linear while inference stays ~250 multiply-adds per item (cheaper than the 64×256 table lookups).
Falsification: if dev accuracy of statfeat does not exceed label-linear (or the majority floor of ~0.895), or the median/difference features do not transfer between tuning split and full train, the family fails and should be dropped.
Deterministic: no RNG, full-batch Adam, fixed iterations; weights file holds folded (standardization absorbed) weights; infer.c recomputes identical features in C.
```

```python
"""label-statfeat: logistic regression on hand-crafted temporal features for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Features per 64-byte window (decoded v = x*8/255 - 4): v (64), first differences (63),
second differences (62), v[i] - median(v[i-2..i+2]) clipped (64) => D = 253.
Full-batch Adam on multinomial logistic loss with L2; feature standardization folded into weights.
weights.bin: int32 magic 0x53463101, d, D, C; float64 W[D*C], b[C]."""
import json, struct, sys

import numpy as np

ITER, LAM, LR = 1500, 1e-3, 0.1
MAGIC = 0x53463101


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(v, axis=1)
    d2 = np.diff(d1, axis=1)
    n, d = v.shape
    mr = np.empty((n, d))
    for i in range(d):
        lo, hi = max(0, i - 2), min(d, i + 3)
        mr[:, i] = v[:, i] - np.median(v[:, lo:hi], axis=1)
    return np.hstack([v, d1, d2, mr])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    F = feats(X)
    D = F.shape[1]
    mu, sd = F.mean(0), F.std(0)
    sd[sd < 1e-8] = 1.0
    Z = (F - mu) / sd
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0

    W = np.zeros((D, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, ITER + 1):
        S = Z @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + LAM * W
        gb = G.sum(0)
        for p, g, m, vv in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9; m += 0.1 * g
            vv *= 0.999; vv += 0.001 * g * g
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)

    Wf = W / sd[:, None]
    bf = b - (W * (mu / sd)[:, None]).sum(0)
    out = struct.pack("<4i", MAGIC, d, D, C)
    out += Wf.astype("<f8").tobytes() + bf.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-statfeat: ./infer weights.bin in.rec N
 * Recomputes the hand-crafted temporal features (samples, d1, d2, median-filter residuals)
 * in double precision and applies the folded logistic weights; writes one class byte per item.
 * Format: int32 magic 0x53463101, d, D, C; float64 W[D*C] row-major (feature-major), b[C]. */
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

/* median of a[0..m-1], m <= 5, via insertion sort (numpy convention: even count averages middles) */
static double median5(double *a, int m) {
    for (int i = 1; i < m; i++) { double x = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > x) { a[j + 1] = a[j]; j--; } a[j + 1] = x; }
    return (m & 1) ? a[m / 2] : 0.5 * (a[m / 2 - 1] + a[m / 2]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53463101) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d < 1 || D < 1 || D != d + (d - 1) + (d - 2) + d || C < 1 || C > 256 ||
        nw != 16 + 8L * (long)D * C + 8L * C) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *W = (const double *)(hd + 4), *b = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *v = malloc(sizeof(double) * d);
    double *f = malloc(sizeof(double) * D);
    double *s = malloc(sizeof(double) * C);
    double med[5];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) v[j] = (double)xi[j] * (8.0 / 255.0) - 4.0;
        int o = 0;
        for (int j = 0; j < d; j++) f[o++] = v[j];
        for (int j = 0; j + 1 < d; j++) f[o++] = v[j + 1] - v[j];
        for (int j = 0; j + 2 < d; j++) f[o++] = v[j] - 2.0 * v[j + 1] + v[j + 2];
        for (int j = 0; j < d; j++) {
            int lo = j - 2 < 0 ? 0 : j - 2, hi = j + 3 > d ? d : j + 3, m = 0;
            for (int q = lo; q < hi; q++) med[m++] = v[q];
            f[o++] = v[j] - median5(med, m);
        }
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int j = 0; j < D; j++) {
            double fj = f[j];
            if (fj != 0.0) for (int c = 0; c < C; c++) s[c] += W[(long)j * C + c] * fj;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```