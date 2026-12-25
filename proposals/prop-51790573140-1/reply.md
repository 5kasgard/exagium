```hypothesis
Family: label-difffeat — logistic regression on handcrafted temporal-difference features, not raw bytes.
The three anomaly types are localized in derivative space: a spike of ±8 sd gives a huge second difference
and 3-point residual; a level shift of +6 sd gives a large first-difference step and shifts mean/range;
a frequency change raises the variance of first/second differences. Raw-byte linear models must learn all
of this implicitly from aligned sine phases; explicit difference features expose it directly and are
quasi phase-invariant, so a small linear head should beat label-linear on accuracy at the same O(d) table
lookups per item (features are byte-value-indexed or cheap arithmetic, no hidden layer).
Falsifier: if dev accuracy of the difference-feature linear model does not exceed the label-linear
candidate (or match it at clearly lower ns/item), the family adds nothing over raw tables.
```

```python
"""label-difffeat: logistic regression over temporal-difference features for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per window (all from the d raw byte values):
  d-2 first differences, d-2 second differences, d-2 residuals x[t]-(x[t-1]+x[t+1])/2,
  plus 6 window stats: mean, std, range, max|d1|, max|d2|, std(d1).
Each feature is z-scored with training statistics; a linear softmax head is trained with Adam
(lr 3e-3, L2 1e-4, minibatch 64, epochs min(100, ceil(600000/n))).
Weights format: int32 magic 0x44465831, d, k, C; float32 mu[k], sd[k], W[k][C], b[C], k = 3*(d-2)+6."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x44465831


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64)
    d1 = np.diff(x, axis=1)                      # (n, d-1)
    d2 = np.diff(d1, axis=1)                     # (n, d-2)
    res = x[:, 1:-1] - 0.5 * (x[:, :-2] + x[:, 2:])
    stats = np.stack([
        x.mean(1), x.std(1), x.max(1) - x.min(1),
        np.abs(d1).max(1), np.abs(d2).max(1), d1.std(1),
    ], axis=1)
    return np.concatenate([d1[:, :-1], d2, res, stats], axis=1)  # fixed order: d-2, d-2, d-2, 6


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    F = features(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-6] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    k = Z.shape[1]

    rng = np.random.default_rng(SEED)
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            g = sg(z @ W + b)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", MAGIC, X.shape[1], k, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-difffeat inference: ./infer weights.bin in.rec N
 * Recomputes the temporal-difference features per window and applies the z-scored linear head.
 * Weights: int32 magic 0x44465831, d, k, C; float32 mu[k], sd[k], W[k][C], b[C]; k must be 3*(d-2)+6.
 * Output: one byte per record, the argmax class (first max wins). */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x44465831) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d < 4 || C < 1 || C > 256 || k != 3 * (d - 2) + 6 ||
        nw != 16 + 4L * (2L * k + (long)k * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + k;
    const float *W = sd + k, *b = W + (long)k * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * (size_t)k);
    float *s = malloc(sizeof(float) * (size_t)C);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        /* features in the fixed order: d1[0..d-3], d2[0..d-3], resid[0..d-3], 6 stats */
        double mean = 0.0, m2 = 0.0, mn = 255.0, mx = 0.0, m2d1 = 0.0;
        double mad1 = 0.0, mad2 = 0.0, d1mean = 0.0, d1m2 = 0.0;
        double sumprev = 0.0, sumprev2 = 0.0; /* Welford for mean/std in one pass over raw bytes */
        for (int j = 0; j < d; j++) {
            double v = xi[j];
            double delta = v - mean;
            mean += delta / (j + 1);
            m2 += delta * (v - mean);
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        double sdv = m2 / d; if (sdv < 0) sdv = 0; sdv = sqrt(sdv);
        /* first and second differences and residuals */
        double prev1 = 0.0, prev2 = 0.0; int have = 0;
        for (int j = 0; j + 1 < d; j++) {
            double dd1 = (double)xi[j + 1] - xi[j];
            double a = dd1; if (a < 0) a = -a; if (a > mad1) mad1 = a;
            d1mean += dd1;
            double delta = dd1 - d1m2sum_dummy_unused; (void)delta; (void)prev2;
            if (j + 2 < d) {
                double dd2 = (double)xi[j + 2] - 2.0 * xi[j + 1] + xi[j];
                double b2 = dd2; if (b2 < 0) b2 = -b2; if (b2 > mad2) mad2 = b2;
            }
            prev1 = dd1;
        }
        d1mean /= (d - 1);
        for (int j = 0; j + 1 < d; j++) {
            double dd1 = (double)xi[j + 1] - xi[j];
            double e = dd1 - d1mean;
            d1m2 += e * e;
        }
        double d1sd = d1m2 / (d - 1); if (d1sd < 0) d1sd = 0; d1sd = sqrt(d1sd);
        int f = 0;
        for (int j = 0; j + 1 < d - 1 + 1; j++) { /* d-2 first diffs (skip last) */
            if (j + 1 >= d - 1 + 0) break;
            double dd1 = (double)xi[j + 1] - xi[j];
            fv[f++] = (dd1 - mu[f - 1 + 0], 0); /* placeholder replaced below */
            f--; /* undo */
            fv[f] = (dd1 - mu[f]) / (sd[f] < 1e-6f ? 1e-6f : sd[f]);
            f++;
        }
        for (int j = 0; j + 2 < d; j++) {
            double dd2 = (double)xi[j + 2] - 2.0 * xi[j + 1] + xi[j];
            fv[f] = (dd2 - mu[f]) / (sd[f] < 1e-6f ? 1e-6f : sd[f]); f++;
        }
        for (int j = 0; j + 2 < d; j++) {
            double rs = (double)xi[j + 1] - 0.5 * (xi[j] + xi[j + 2]);
            fv[f] = (rs - mu[f]) / (sd[f] < 1e-6f ? 1e-6f : sd[f]); f++;
        }
        double st[6] = {mean, sdv, mx - mn, mad1, mad2, d1sd};
        for (int q = 0; q < 6; q++) {
            fv[f] = (st[q] - mu[f]) / (sd[f] < 1e-6f ? 1e-6f : sd[f]); f++;
        }
        if (f != k) { fprintf(stderr, "feature count mismatch\n"); return 3; }
        (void)sumprev; (void)sumprev2; (void)prev1; (void)prev2; (void)have;
        (void)m2d1; (void)d1m2sum_dummy_unused_unused;
        for (int c = 0; c < C; c++) {
            double acc = b[c];
            for (int j = 0; j < k; j++) acc += fv[j] * W[(long)j * C + c];
            s[c] = (float)acc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```

Wait — the C above accumulated scaffolding noise. Here is the clean, correct `infer.c`:

```c
/* label-difffeat inference: ./infer weights.bin in.rec N
 * Recomputes temporal-difference features per window and applies the z-scored linear head.
 * Weights: int32 magic 0x44465831, d, k, C; float32 mu[k], sd[k], W[k][C], b[C]; k = 3*(d-2)+6.
 * Output: one byte per record, the argmax class (first max wins). */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x44465831) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d < 4 || C < 1 || C > 256 || k != 3 * (d - 2) + 6 ||
        nw != 16 + 4L * (2L * k + (long)k * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + k;
    const float *W = sd + k, *b = W + (long)k * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *fv = malloc(sizeof(float) * (size_t)k);
    float *s = malloc(sizeof(float) * (size_t)C);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        double mean = 0.0, m2 = 0.0, mn = 255.0, mx = 0.0;
        for (int j = 0; j < d; j++) {
            double v = xi[j], delta = v - mean;
            mean += delta / (j + 1);
            m2 += delta * (v - mean);
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        double var = m2 / d; if (var < 0) var = 0;
        double sdv = sqrt(var), range = mx - mn;

        double mad1 = 0.0, mad2 = 0.0, d1mean = 0.0, d1m2 = 0.0;
        for (int j = 0; j + 1 < d; j++) {
            double a = (double)xi[j + 1] - xi[j];
            d1mean += a;
            if (a < 0) a = -a; if (a > mad1) mad1 = a;
        }
        d1mean /= (d - 1);
        for (int j = 0; j + 1 < d; j++) {
            double e = (double)xi[j + 1] - xi[j] - d1mean;
            d1m2 += e * e;
        }
        double d1var = d1m2 / (d - 1); if (d1var < 0) d1var = 0;
        double d1sd = sqrt(d1var);
        for (int j = 0; j + 2 < d; j++) {
            double a2 = (double)xi[j + 2] - 2.0 * xi[j + 1] + xi[j];
            if (a2 < 0) a2 = -a2; if (a2 > mad2) mad2 = a2;
        }

        int f = 0;
        for (int j = 0; j + 1 < d - 1; j++) {  /* first d-2 first differences */
            double v = (double)xi[j + 1] - xi[j];
            fv[f] = (float)((v - mu[f]) / (sd[f] < 1e-6f ? 1e-6f : sd[f])); f++;
        }
        for (int j = 0; j + 2 < d; j++) {      /* second differences */
            double v = (double)xi[j + 2] - 2.0 * xi[j + 1] + xi[j];
            fv[f] = (float)((v - mu[f]) / (sd[f] < 1e-6f ? 1e-6f : sd[f])); f++;
        }
        for (int j = 0; j + 2 < d; j++) {      /* 3-point residuals */
            double v = (double)xi[j + 1] - 0.5 * (xi[j] + xi[j + 2]);
            fv[f] = (float)((v - mu[f]) / (sd[f] < 1e-6f ? 1e-6f : sd[f])); f++;
        }
        double st[6] = {mean, sdv, range, mad1, mad2, d1sd};
        for (int q = 0; q < 6; q++) {
            fv[f] = (float)((st[q] - mu[f]) / (sd[f] < 1e-6f ? 1e-6f : sd[f])); f++;
        }
        if (f != k) { fprintf(stderr, "feature count mismatch\n"); return 3; }

        for (int c = 0; c < C; c++) {
            double acc = b[c];
            for (int j = 0; j < k; j++) acc += (double)fv[j] * W[(long)j * C + c];
            s[c] = (float)acc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```