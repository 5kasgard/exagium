```hypothesis
Family: label-lda (Linear Discriminant Analysis with shrinkage and z-scoring).
Why: Optdigits pixels (0-16) are roughly Gaussian per class; LDA's generative assumption fits well and yields a linear decision boundary identical inference cost to label-linear but with better-calibrated weights. Shrinkage stabilizes the 64×64 covariance with only 2867 samples. Z-scoring handles per-pixel variance differences.
Failure signal: If dev accuracy ≤ 0.9613 (label-linear), the Gaussian/shared-covariance assumption is too restrictive or shrinkage grid is insufficient.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
SHRINKAGE_GRID = [0.0, 0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def zscore_fit(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return mu, sd


def zscore_apply(X, mu, sd):
    return (X - mu) / sd


def lda_train(X, y, C, shrinkage):
    n, d = X.shape
    priors = np.bincount(y, minlength=C).astype(np.float64) / n
    means = np.zeros((C, d), np.float64)
    for c in range(C):
        means[c] = X[y == c].mean(axis=0)
    global_mean = X.mean(axis=0)
    Sw = np.zeros((d, d), np.float64)
    for c in range(C):
        Xc = X[y == c] - means[c]
        Sw += Xc.T @ Xc
    trace_Sw = np.trace(Sw)
    target = (trace_Sw / d) * np.eye(d, dtype=np.float64)
    Sw_reg = (1.0 - shrinkage) * Sw + shrinkage * target
    Sw_inv = np.linalg.inv(Sw_reg)
    W = (Sw_inv @ means.T).astype(np.float32)  # d x C
    b = np.zeros(C, np.float32)
    for c in range(C):
        mc = means[c]
        b[c] = np.float32(-0.5 * mc @ Sw_inv @ mc + math.log(priors[c] + 1e-12))
    return W, b


def evaluate(X, y, W, b):
    scores = X @ W + b
    pred = scores.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]
    tune_size = n // 5
    train_size = n - tune_size
    X_train, X_tune = X[:train_size], X[train_size:]
    y_train, y_tune = y[:train_size], y[train_size:]

    mu, sd = zscore_fit(X_train)
    X_train_z = zscore_apply(X_train, mu, sd)
    X_tune_z = zscore_apply(X_tune, mu, sd)

    best_acc, best_shrink, best_W, best_b = -1.0, 0.0, None, None
    for sh in SHRINKAGE_GRID:
        W, b = lda_train(X_train_z, y_train, C, sh)
        acc = evaluate(X_tune_z, y_tune, W, b)
        if acc > best_acc:
            best_acc, best_shrink, best_W, best_b = acc, sh, W, b

    # Retrain on all data with best shrinkage
    mu_all, sd_all = zscore_fit(X)
    X_all_z = zscore_apply(X, mu_all, sd_all)
    W, b = lda_train(X_all_z, y, C, best_shrink)

    # Pack weights: magic, d, C, reserved; mean[d], std[d], W[d*C], b[C]
    magic = 0x4C444131  # "LDA1"
    out = struct.pack("<4i", magic, d, C, 0)
    out += mu_all.astype("<f4").tobytes()
    out += sd_all.astype("<f4").tobytes()
    out += best_W.astype("<f4").tobytes()
    out += best_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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
    if (nw < 16 || hd[0] != 0x4C444131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * d + 4L * d + 4L * d * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *W    = std + d;
    const float *b    = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < d; j++) {
            float xj = (xi[j] - mean[j]) / std[j];
            if (xj != 0.0f) {
                const float *wj = W + (long)j * C;
                for (int c = 0; c < C; c++) scores[c] += xj * wj[c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```