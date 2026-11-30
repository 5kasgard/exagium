```hypothesis
We propose "label-lda", a Linear Discriminant Analysis classifier with shrinkage regularization.
LDA models each class as a Gaussian with a shared covariance matrix, yielding a linear decision boundary.
On optdigits the 64 pixel-count features are ordinal and likely share similar covariance across digits,
making LDA a strong fit. Shrinkage (diagonal loading) stabilizes the covariance estimate on the modest
training set. The shrinkage parameter is chosen on the tuning split (last 20% of train.in).
Inference is a single dot product per class, matching label-linear's computational cost (≈5k Ir/item)
but with generative rather than discriminative training. If dev accuracy does not exceed label-linear's
0.9613, it would indicate the shared-covariance Gaussian assumption is too restrictive for this task.
```

```python
"""label-lda: Linear Discriminant Analysis with shrinkage for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes ordinal features by z-scoring (mean/std from training data), then fits LDA with
pooled covariance + lambda*I. Lambda chosen on last 20% of train.in (file order).
Exports raw-space linear coefficients: int32 magic 0x4C444131, d, C; float32 W[C][d], b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LAMBDA_GRID = [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
RIDGE = 1e-6  # tiny ridge for numerical stability even when lambda=0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def lda_fit(X, y, C, lam):
    """Fit LDA on standardized X (n, d), return w_raw (C, d), b_raw (C,), mu (d,), sd (d,)."""
    n, d = X.shape
    # class stats
    priors = np.zeros(C, np.float64)
    means = np.zeros((C, d), np.float64)
    for c in range(C):
        mask = (y == c)
        nc = mask.sum()
        priors[c] = nc / n
        means[c] = X[mask].mean(axis=0)
    # pooled covariance
    cov = np.zeros((d, d), np.float64)
    for c in range(C):
        Xc = X[y == c] - means[c]
        cov += Xc.T @ Xc
    cov /= n
    cov += (lam + RIDGE) * np.eye(d)
    # inverse covariance
    inv_cov = np.linalg.inv(cov)
    # discriminant coefficients on standardized space
    w_std = (inv_cov @ means.T).T          # (C, d)
    b_std = -0.5 * np.sum(means * w_std, axis=1) + np.log(priors)
    return w_std, b_std


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    # standardization parameters on full training set (will be recomputed for each split)
    def standardize(X_sub):
        mu = X_sub.mean(axis=0)
        sd = X_sub.std(axis=0)
        sd[sd == 0] = 1.0
        return (X_sub - mu) / sd, mu, sd

    # tuning split: last 20% in file order
    tune_size = int(0.2 * n)
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)

    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    # standardize tuning training portion
    X_train_std, mu_tr, sd_tr = standardize(X_train.astype(np.float64))
    X_tune_std = (X_tune.astype(np.float64) - mu_tr) / sd_tr

    best_lam, best_acc = LAMBDA_GRID[0], -1.0
    for lam in LAMBDA_GRID:
        w_std, b_std = lda_fit(X_train_std, y_train, C, lam)
        # convert to raw space for inference on standardized tune data
        scores = X_tune_std @ w_std.T + b_std
        pred = scores.argmax(axis=1)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc, best_lam = acc, lam

    # final training on all data with best lambda
    X_all_std, mu_all, sd_all = standardize(X.astype(np.float64))
    w_std, b_std = lda_fit(X_all_std, y, C, best_lam)

    # convert to raw-space coefficients: w_raw = w_std / sd, b_raw = b_std - sum(mu * w_std / sd)
    w_raw = (w_std / sd_all).astype(np.float32)          # (C, d)
    b_raw = (b_std - np.sum(mu_all * w_std / sd_all, axis=1)).astype(np.float32)  # (C,)

    # write weights.bin
    magic = 0x4C444131  # "LDA1"
    out = struct.pack("<3i", magic, d, C)
    out += w_raw.astype("<f4").tobytes()
    out += b_raw.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    np.random.seed(SEED)
    main()
```

```c
/* label-lda inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixel counts). Output record: 1 byte (class 0..9).
 * Weights format: int32 magic(0x4C444131), d, C; float32 W[C][d], b[C] (little-endian). */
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
    if (nw < 12 || hd[0] != 0x4C444131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * C * (d + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 3);   // size C*d
    const float *b = W + (long)C * d;           // size C

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < d; j++) {
            float xv = (float)xi[j];
            for (int c = 0; c < C; c++) scores[c] += xv * W[(long)c * d + j];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```