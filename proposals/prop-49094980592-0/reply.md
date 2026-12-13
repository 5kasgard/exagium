```hypothesis
Family: label-lda (Linear Discriminant Analysis). LDA models each class as a Gaussian with a shared covariance matrix, yielding a linear decision boundary. On optdigits the pixel counts are approximately Gaussian per class, so LDA often beats logistic regression (label-linear) while retaining the same O(d·C) inference cost. We tune the covariance shrinkage on the last 20% of train.in. Failure to exceed label-linear (0.9613 dev accuracy) would mean the Gaussian assumption is too restrictive or the covariance is too noisy for 2867 samples.
```

```python
import json, math, struct, sys

import numpy as np

SHRINKAGE_GRID = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
SEED = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def evaluate(X, y, means, Sigma_inv, bias):
    scores = X @ (Sigma_inv @ means.T) + bias
    return (scores.argmax(axis=1) == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float32)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]

    # Tuning split: last 20% in file order
    split = int(0.8 * n)
    X_tr, X_tune = X[:split], X[split:]
    y_tr, y_tune = y[:split], y[split:]

    best_shrinkage = 1e-4
    best_acc = -1.0

    for shrinkage in SHRINKAGE_GRID:
        # Class means on training split
        means = np.zeros((C, d), dtype=np.float32)
        counts = np.zeros(C, dtype=np.int32)
        for c in range(C):
            mask = (y_tr == c)
            counts[c] = mask.sum()
            if counts[c] > 0:
                means[c] = X_tr[mask].mean(axis=0)

        # Pooled covariance with shrinkage
        X_centered = X_tr - means[y_tr]
        Sigma = (X_centered.T @ X_centered) / (X_tr.shape[0] - C)
        Sigma += shrinkage * np.eye(d, dtype=np.float32)

        try:
            Sigma_inv = np.linalg.inv(Sigma)
        except np.linalg.LinAlgError:
            continue

        # Weights and biases
        W = Sigma_inv @ means.T  # d x C
        bias = np.zeros(C, dtype=np.float32)
        for c in range(C):
            bias[c] = -0.5 * means[c] @ W[:, c] + math.log(counts[c] / X_tr.shape[0])

        acc = evaluate(X_tune, y_tune, means, Sigma_inv, bias)
        if acc > best_acc:
            best_acc = acc
            best_shrinkage = shrinkage

    # Retrain on all data with best shrinkage
    means = np.zeros((C, d), dtype=np.float32)
    counts = np.zeros(C, dtype=np.int32)
    for c in range(C):
        mask = (y == c)
        counts[c] = mask.sum()
        means[c] = X[mask].mean(axis=0)

    X_centered = X - means[y]
    Sigma = (X_centered.T @ X_centered) / (n - C)
    Sigma += best_shrinkage * np.eye(d, dtype=np.float32)
    Sigma_inv = np.linalg.inv(Sigma)

    W = Sigma_inv @ means.T
    bias = np.zeros(C, dtype=np.float32)
    for c in range(C):
        bias[c] = -0.5 * means[c] @ W[:, c] + math.log(counts[c] / n)

    # Export: magic, d, C, W (row-major d*C floats), bias (C floats)
    magic = 0x4C444101
    out = struct.pack("<3i", magic, d, C)
    out += W.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 12 || hd[0] != 0x4C444101) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || nw != 12 + 4L * ((long)d * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 3);
    const float *bias = W + (long)d * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            float xj = (float)xi[j];
            for (int c = 0; c < C; c++) scores[c] += xj * W[(long)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```