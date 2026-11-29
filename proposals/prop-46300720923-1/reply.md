```hypothesis
Family: label-lda (Linear Discriminant Analysis with per-pixel z-scoring and shrinkage).
Why: Optdigits pixels are roughly Gaussian per class; LDA exploits shared covariance for a linear decision boundary, often outperforming logistic regression on small datasets with correlated features. The per-pixel z-scoring matches the linear baseline's preprocessing, and shrinkage regularizes the covariance for better generalization.
Failure: If dev accuracy ≤ label-linear (0.9613) or inference cost exceeds label-linear (5058 Ir/item), the model does not meet the goal.
```

```python
"""label-lda: Linear Discriminant Analysis with per-pixel z-scoring and shrinkage.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports weights in the same format as label-linear (magic 0x54424C31, d, H=0, C)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]  # shrinkage candidates


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def zscore(X, mean=None, std=None):
    if mean is None:
        mean = X.mean(axis=0)
    if std is None:
        std = X.std(axis=0)
    std[std == 0] = 1.0
    return (X - mean) / std, mean, std


def train_lda(X, y, C, lam):
    """X: (n, d) already z-scored. Returns W (d, C), b (C,)."""
    n, d = X.shape
    class_means = np.zeros((C, d))
    class_counts = np.zeros(C)
    for c in range(C):
        mask = (y == c)
        class_counts[c] = mask.sum()
        class_means[c] = X[mask].mean(axis=0)
    # pooled covariance
    Sigma = np.zeros((d, d))
    for c in range(C):
        mask = (y == c)
        Xc = X[mask] - class_means[c]
        Sigma += Xc.T @ Xc
    Sigma /= (n - C)
    # regularize
    Sigma_reg = Sigma + lam * np.eye(d)
    # solve Sigma_reg * W = class_means.T
    W = np.linalg.solve(Sigma_reg, class_means.T)  # (d, C)
    priors = class_counts / n
    b = -0.5 * np.sum(class_means * W, axis=0) + np.log(priors)
    return W, b


def accuracy(X, y, W, b):
    scores = X @ W + b
    preds = np.argmax(scores, axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]

    # split: last 20% for tuning
    n = len(X)
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    # z-score on train portion
    X_train_z, mean_train, std_train = zscore(X_train.astype(np.float64))
    X_tune_z, _, _ = zscore(X_tune.astype(np.float64), mean_train, std_train)

    best_lam, best_acc = LAMBDAS[0], -1.0
    for lam in LAMBDAS:
        W, b = train_lda(X_train_z, y_train, C, lam)
        acc = accuracy(X_tune_z, y_tune, W, b)
        if acc > best_acc:
            best_acc, best_lam = acc, lam

    # retrain on full data with best lambda
    X_full_z, mean_full, std_full = zscore(X.astype(np.float64))
    W, b = train_lda(X_full_z, y, C, best_lam)

    # build lookup tables T[j, v, c] = W[j, c] * (v - mean_j) / std_j
    # W shape (d, C)
    T = np.empty((d, 256, C), dtype=np.float32)
    for j in range(d):
        scale = W[j, :] / std_full[j]  # (C,)
        offset = -W[j, :] * mean_full[j] / std_full[j]  # (C,)
        for v in range(256):
            T[j, v, :] = scale * v + offset
    b1 = b.astype(np.float32)

    # pack weights: magic, d, H=0, C, T, b1
    out = struct.pack("<4i", 0x54424C31, d, 0, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Table family (linear) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```