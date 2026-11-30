```hypothesis
Family: label-lda (Linear Discriminant Analysis with shrinkage).
Why: LDA provides a generative linear classifier that often matches or exceeds logistic regression on small, well-behaved datasets like optdigits. Shrinkage regularizes the shared covariance for stability. Inference is a single dot product per class (like label-linear) but with a closed-form solution that may generalize better.
Failure: If dev accuracy ≤ 0.9613 (label-linear) or instructions/item significantly exceed label-linear's ~5k.
```

```python
"""Linear Discriminant Analysis with shrinkage for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (fixed seed), single thread, stdlib + numpy only.
Weights format: magic 0x4C444131, d, C; float32 feature_means[d], feature_stds[d];
for each class: float32 w_c[d], b_c."""
import json, math, struct, sys

import numpy as np

SEED = 1
SHRINKAGE_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
RIDGE = 1e-10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def lda_train(X, y, C, shrinkage):
    """X: (n, d) float32 standardized, y: (n,) int. Returns (W, b) where W: (C, d), b: (C)."""
    n, d = X.shape
    priors = np.bincount(y, minlength=C).astype(np.float64) / n
    means = np.zeros((C, d), dtype=np.float64)
    for c in range(C):
        means[c] = X[y == c].mean(axis=0)
    # pooled covariance
    cov = np.zeros((d, d), dtype=np.float64)
    for c in range(C):
        Xc = X[y == c] - means[c]
        cov += Xc.T @ Xc
    cov /= (n - C)
    # shrinkage toward diagonal
    if shrinkage > 0:
        diag = np.diag(np.diag(cov))
        cov = (1 - shrinkage) * cov + shrinkage * diag
    # add tiny ridge for numerical stability
    cov.flat[::d + 1] += RIDGE
    # invert
    try:
        cov_inv = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        cov_inv = np.linalg.pinv(cov)
    W = (means @ cov_inv).astype(np.float32)  # (C, d)
    b = (-0.5 * np.sum(means * W, axis=1) + np.log(priors)).astype(np.float32)
    return W, b


def evaluate(X, y, W, b):
    scores = X @ W.T + b  # (n, C)
    pred = np.argmax(scores, axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X_bytes.shape[0]

    # tuning split: last 20% in file order
    tune_start = int(0.8 * n)
    idx_train = np.arange(tune_start)
    idx_tune = np.arange(tune_start, n)

    # standardize on training portion
    mean = X_bytes[idx_train].mean(axis=0).astype(np.float32)
    std = X_bytes[idx_train].std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_train = (X_bytes[idx_train].astype(np.float32) - mean) / std
    X_tune = (X_bytes[idx_tune].astype(np.float32) - mean) / std
    y_train = y[idx_train]
    y_tune = y[idx_tune]

    best_shrinkage = 0.0
    best_acc = -1.0
    for shr in SHRINKAGE_GRID:
        W, b = lda_train(X_train, y_train, C, shr)
        acc = evaluate(X_tune, y_tune, W, b)
        if acc > best_acc:
            best_acc = acc
            best_shrinkage = shr

    # retrain on all data with best shrinkage
    mean_all = X_bytes.mean(axis=0).astype(np.float32)
    std_all = X_bytes.std(axis=0).astype(np.float32)
    std_all[std_all == 0] = 1.0
    X_all = (X_bytes.astype(np.float32) - mean_all) / std_all
    W_final, b_final = lda_train(X_all, y, C, best_shrinkage)

    # write weights.bin
    magic = 0x4C444131  # "LDA1"
    header = struct.pack("<3i", magic, d, C)
    body = mean_all.astype("<f4").tobytes() + std_all.astype("<f4").tobytes()
    body += W_final.astype("<f4").tobytes() + b_final.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Linear Discriminant Analysis inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 12 || hd[0] != 0x4C444131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256) { fprintf(stderr, "bad class count\n"); return 3; }
    long expected = 12 + 4L * (2L * d + (long)C * (d + 1));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *std = mean + d;
    const float *W = std + d;
    const float *b = W + (long)C * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_std = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            x_std[j] = (xi[j] - mean[j]) / std[j];
        }
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            const float *wc = W + (long)c * d;
            for (int j = 0; j < d; j++) sum += x_std[j] * wc[j];
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```