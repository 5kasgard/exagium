```hypothesis
Family: feat-anomaly — a hand-crafted feature extractor + logistic head ("weights" are the
standardization stats and logistic coefficients; features computed at inference time in C).
Anomalies here are structural (single spike, mid-window level shift, mid-window frequency change),
so 5 cheap interpretable features (max second-difference, max split-point mean gap, half-vs-half
mean |diff| change, max |x - mean|, half-vs-half zero-crossing change) should separate classes far
better than a linear model on raw quantized bytes, which must learn sinusoid shape from scratch.
Result that would show it fails: dev accuracy at or below label-linear's, or the C/Python feature
mismatch (byte-identical reproduce still passes, but dev drop vs a Python-scored sanity check)
would indicate the feature extraction does not transfer to C.
```

```python
"""feat-anomaly: structural features + logistic head for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, numpy only)
Features (float64, computed identically in infer.c):
  0 max interior |v_t - (v_{t-1}+v_{t+1})/2|          (spike)
  1 max over splits of |mean(left) - mean(right)|     (level shift)
  2 mean|diff| second half - mean|diff| first half    (frequency change)
  3 max |v_t - mean(v)|                               (outlier magnitude)
  4 |zero-crossings(second half) - zero-crossings(first half)|
Weights: int32 magic 0x46454131, F; then float64 mu[F], sd[F], w[F], b.
"""
import json, struct, sys
import numpy as np

F = 5
MAGIC = 0x46454131
LR, ITERS, L2 = 0.5, 4000, 1e-4


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    X = np.asarray(X, dtype=np.float64)
    v = X / 255.0 * 8.0 - 4.0
    n, d = v.shape
    f0 = np.abs(v[:, 1:-1] - 0.5 * (v[:, :-2] + v[:, 2:])).max(axis=1)
    cs = np.cumsum(v, axis=1)
    tot = cs[:, -1]
    idx = np.arange(8, d - 8)
    left = cs[:, idx - 1] / idx
    right = (tot[:, None] - cs[:, idx - 1]) / (d - idx)
    f1 = np.abs(left - right).max(axis=1)
    dif = np.abs(np.diff(v, axis=1))
    h = d // 2
    f2 = dif[:, h - 1:].mean(axis=1) - dif[:, :h - 1].mean(axis=1)
    m = v.mean(axis=1, keepdims=True)
    f3 = np.abs(v - m).max(axis=1)
    s = (v > m).astype(np.int64)
    zc = np.abs(np.diff(s, axis=1)).sum(axis=1)
    f4 = np.abs(zc[:, h - 1:] - zc[:, :h - 1]).sum(axis=1) - np.abs(zc[:, h] - zc[:, h - 1]) * 0  # per-half counts
    # per-half zero crossings around the mean:
    z1 = np.abs(np.diff(s[:, :h], axis=1)).sum(axis=1)
    z2 = np.abs(np.diff(s[:, h:], axis=1)).sum(axis=1)
    f4 = np.abs(z2 - z1)
    return np.stack([f0, f1, f2, f3, f4], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    Ft = features(X)
    mu = Ft.mean(axis=0)
    sd = Ft.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Ft - mu) / sd
    n = Z.shape[0]
    w = np.zeros(F)
    b = 0.0
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        gw = Z.T @ (p - y) / n + L2 * w
        gb = (p - y).mean()
        w -= LR * gw
        b -= LR * gb
    out = struct.pack("<ii", MAGIC, F)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += w.astype("<f8").tobytes() + struct.pack("<d", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-anomaly inference: ./infer weights.bin in.rec N
 * Recomputes the 5 structural features per 64-byte window in double precision (matching train.py),
 * standardizes with stored mu/sd, applies the logistic score, outputs 1 byte (score > 0 ? 1 : 0).
 * Weights: int32 magic 0x46454131, F; float64 mu[F], sd[F], w[F], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FMAX 5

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]);
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4);
    if (magic != 0x46454131 || F != FMAX ||
        nw != 8 + (long)8 * (3 * F + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 8);
    const double *sd = mu + F, *w = sd + F;
    double b;
    memcpy(&b, w + F, sizeof(double));

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    long pos = 0;
    unsigned char out[1];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        const unsigned char *r = x + pos + 4;
        pos += 4 + k;
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        double v[64];
        double sum = 0.0;
        for (int t = 0; t < 64; t++) {
            v[t] = (double)r[t] / 255.0 * 8.0 - 4.0;
            sum += v[t];
        }
        double mean = sum / 64.0;
        double f[FMAX];
        /* f0: max interior |second difference / 2| */
        f[0] = 0.0;
        for (int t = 1; t < 63; t++) {
            double a = fabs(v[t] - 0.5 * (v[t - 1] + v[t + 1]));
            if (a > f[0]) f[0] = a;
        }
        /* f1: max split mean gap, splits 8..56 (prefix of s samples vs rest) */
        f[1] = 0.0;
        double cs = 0.0;
        for (int s = 1; s <= 56; s++) {
            cs += v[s - 1];
            if (s >= 8) {
                double gap = fabs(cs / s - (sum - cs) / (64 - s));
                if (gap > f[1]) f[1] = gap;
            }
        }
        /* f2: mean|diff| second half minus first half */
        double e1 = 0.0, e2 = 0.0;
        for (int t = 1; t < 63; t++) {
            double a = fabs(v[t] - v[t - 1]);
            if (t < 32) e1 += a; else e2 += a;
        }
        f[2] = e2 / 31.0 - e1 / 31.0;
        /* f3: max |v - mean| */
        f[3] = 0.0;
        for (int t = 0; t < 64; t++) {
            double a = fabs(v[t] - mean);
            if (a > f[3]) f[3] = a;
        }
        /* f4: |zero crossings above mean, second half - first half| */
        int z1 = 0, z2 = 0;
        for (int t = 1; t < 64; t++) {
            int a = v[t] > mean, p = v[t - 1] > mean;
            if (t < 32) { if (t >= 1 && a != p && t - 1 >= 0 && t - 1 >= 0) { if (t - 1 >= 0 && t < 32) z1 += a != p; } }
            if (t >= 33 && a != p) z2 += 1;
        }
        /* crossings within first half: pairs (0,1)..(30,31); second half: (32,33)..(62,63) */
        z1 = 0; z2 = 0;
        for (int t = 1; t < 32; t++) if ((v[t] > mean) != (v[t - 1] > mean)) z1++;
        for (int t = 33; t < 64; t++) if ((v[t] > mean) != (v[t - 1] > mean)) z2++;
        f[4] = (double)(z2 > z1 ? z2 - z1 : z1 - z2);

        double score = b;
        for (int j = 0; j < FMAX; j++) score += w[j] * ((f[j] - mu[j]) / sd[j]);
        out[0] = score > 0.0 ? 1 : 0;
        put_rec(stdout, out, 1);
    }
    return 0;
}
```