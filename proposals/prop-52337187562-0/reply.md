```hypothesis
Family: label-resfeat — robust residual features + logistic head. Anomalies here are local
structure breakers: an injected spike makes a huge second difference and a huge deviation from
the local 5-sample moving average; a level shift makes the two half-window means differ; a
frequency change raises mean |first/second difference|. Six hand-crafted, scale-robust features
(max |Δ²x|, |mean2nd−mean1st half|, mean |Δx|, mean |Δ²x|, max |x − MA5(x)|, max−min) capture
all three injected modes directly, so a 7-parameter logistic model on standardized features
should beat a 64-input linear model that must learn the sinusoid shape from scratch (label-linear
cannot represent local nonlinear structure with one weight per byte position × value).
Cost: ~64-byte scan with O(d) features, far cheaper than table lookups over 64×256 tables.
Falsification: if dev accuracy of resfeat ≤ label-linear, the injected anomalies are not well
separated by these features (e.g. noise scale 2 swamps them) and the family should be dropped.
```

```python
"""label-resfeat: robust residual features + logistic head for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features per d-byte window (samples s_i = b_i*8/255 - 4 per the card encoding):
  f1 max|s_i - 2 s_{i-1} + s_{i-2}|   (spike)
  f2 |mean(s[d/2:]) - mean(s[:d/2])|  (level shift)
  f3 mean|s_i - s_{i-1}|              (frequency change)
  f4 mean|second difference|
  f5 max|s_i - 5-sample moving average of s_i|, i in [2, d-3]  (spike)
  f6 max s - min s
Weights: b"RSF1", int32 d, F, C(=2); float32 mu[F], sd[F], w[F], b.
Hyperparameters (learning rate) chosen on the card's tuning split (last 20% of train.in, file order),
then the model is retrained on all of train."""
import json, math, struct, sys

import numpy as np

MAGIC = b"RSF1"
SEED, L2, STEPS = 1, 1e-3, 3000
LR_GRID = [0.03, 0.1, 0.3]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    s = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = s.shape
    d1 = s[:, 1:] - s[:, :-1]
    d2 = d1[:, 1:] - d1[:, :-1]
    f1 = np.abs(d2).max(axis=1)
    f2 = np.abs(s[:, d // 2:].mean(axis=1) - s[:, :d // 2].mean(axis=1))
    f3 = np.abs(d1).mean(axis=1)
    f4 = np.abs(d2).mean(axis=1)
    cs = np.zeros((n, d + 1))
    cs[:, 1:] = np.cumsum(s, axis=1)
    w5 = cs[:, 5:] - cs[:, :-5]          # sums of 5 consecutive samples
    if d >= 5:
        f5 = np.abs(s[:, 2:d - 2] - w5 / 5.0).max(axis=1)
    else:
        f5 = np.zeros(n)
    f6 = s.max(axis=1) - s.min(axis=1)
    return np.stack([f1, f2, f3, f4, f5, f6], axis=1)


def fit(A, y, lr):
    n, F = A.shape
    w = np.zeros(F)
    b = 0.0
    m = np.zeros(F); v = np.zeros(F); mb = 0.0; vb = 0.0
    for t in range(1, STEPS + 1):
        z = A @ w + b
        p = 1.0 / (1.0 + np.exp(-z))
        g = p - y
        gw = A.T @ g / n + L2 * w
        gb = g.sum() / n
        m = 0.9 * m + 0.1 * gw; v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def main():
    card = json.load(open(sys.argv[1]))
    d_bytes = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d_bytes)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X[:1]).shape[1]
    A_all = feats(X)
    mu = A_all.mean(axis=0)
    sd = A_all.std(axis=0); sd[sd == 0] = 1.0
    Z = (A_all - mu) / sd
    # tuning split: last 20% of train.in in file order
    n = len(y)
    ntr = n - n // 5
    best_lr, best_acc = LR_GRID[0], -1.0
    for lr in LR_GRID:
        w, b = fit(Z[:ntr], y[:ntr], lr)
        acc = (((Z[ntr:] @ w + b) > 0).astype(np.float64) == y[ntr:]).mean()
        if acc > best_acc:
            best_lr, best_acc = lr, acc
    w, b = fit(Z, y, best_lr)
    out = (MAGIC + struct.pack("<3i", d_bytes, F, card["classes"])
           + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
           + w.astype("<f4").tobytes() + struct.pack("<f", b))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resfeat infer: ./infer weights.bin in.rec N
 * Computes the same six robust residual features as train.py, standardizes with stored
 * mu/sd, applies the logistic weights, writes one byte per record (1 iff logit > 0).
 * Weights: b"RSF1", int32 d, F, C; float32 mu[F], sd[F], w[F], b. */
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

static double fabs_(double x) { return x < 0 ? -x : x; }

/* features of one window; returns F values in out */
static void features(const unsigned char *xi, int d, double *out, int F) {
    double *s = malloc(sizeof(double) * d);
    for (int i = 0; i < d; i++) s[i] = xi[i] * (8.0 / 255.0) - 4.0;
    double f1 = 0, f3 = 0, f4 = 0, f5 = 0, mx = s[0], mn = s[0];
    for (int i = 1; i < d; i++) {
        double a = fabs_(s[i] - s[i - 1]);
        f3 += a;
        if (i >= 2) {
            double b = fabs_(s[i] - 2 * s[i - 1] + s[i - 2]);
            f4 += b;
            if (b > f1) f1 = b;
        }
        if (s[i] > mx) mx = s[i];
        if (s[i] < mn) mn = s[i];
    }
    f3 /= (d - 1); f4 /= (d - 2);
    double f2 = 0;
    {
        double l = 0, r = 0;
        int h = d / 2;
        for (int i = 0; i < h; i++) l += s[i];
        for (int i = h; i < d; i++) r += s[i];
        f2 = fabs_(r / (d - h) - l / h);
    }
    if (d >= 5) {
        double sum5 = s[0] + s[1] + s[2] + s[3] + s[4];
        for (int i = 2; i <= d - 3; i++) {
            if (i > 2) sum5 += s[i + 2] - s[i - 3];
            double e = fabs_(s[i] - sum5 / 5.0);
            if (e > f5) f5 = e;
        }
    }
    if (F >= 1) out[0] = f1;
    if (F >= 2) out[1] = f2;
    if (F >= 3) out[2] = f3;
    if (F >= 4) out[3] = f4;
    if (F >= 5) out[4] = f5;
    if (F >= 6) out[5] = mx - mn;
    free(s);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "RSF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, F, C;
    memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (d < 1 || F < 1 || F > 64 || C != 2 || nw != 16 + 4L * (3L * F + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + F, *w = sd + F;
    float b; memcpy(&b, w + F, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * F);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, fv, F);
        double z = b;
        for (int j = 0; j < F; j++) z += w[j] * ((fv[j] - (double)mu[j]) / (double)sd[j]);
        unsigned char cls = z > 0.0 ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```