```hypothesis
Family: label-lda (Linear Discriminant Analysis). LDA models each class as a Gaussian with a shared covariance matrix, yielding linear decision boundaries. It is deterministic, trains in closed form (very fast), and inference is a single matrix-vector product per class. For optdigits, the 8×8 pixel counts (0–16) are roughly symmetric and may satisfy Gaussian assumptions better than the discriminative logistic regression used in label-linear. We tune a ridge regularization parameter on the tuning split (last 20% of train) to stabilize the covariance estimate. If dev accuracy does not exceed label-linear (0.9613), the Gaussian assumption is too crude for this data.
```

```python
"""Linear Discriminant Analysis for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic, single-threaded, stdlib + numpy only.
Weights format: int32 magic 0x4C444101, d, C, 0; float32 W[C][d], float32 b[C]."""
import json, math, struct, sys

import numpy as np


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # tuning split: last 20% in file order
    val_size = n // 5
    train_size = n - val_size
    X_train, y_train = X[:train_size], y[:train_size]
    X_val, y_val = X[train_size:], y[train_size:]

    # grid of ridge regularization parameters
    lambdas = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
    best_lambda = lambdas[0]
    best_acc = -1.0

    for lam in lambdas:
        # class means
        mu = np.zeros((C, d), dtype=np.float64)
        priors = np.zeros(C, dtype=np.float64)
        for c in range(C):
            mask = (y_train == c)
            cnt = mask.sum()
            if cnt == 0:
                continue
            mu[c] = X_train[mask].mean(axis=0)
            priors[c] = cnt / train_size

        # pooled covariance
        Sigma = np.zeros((d, d), dtype=np.float64)
        for c in range(C):
            mask = (y_train == c)
            cnt = mask.sum()
            if cnt == 0:
                continue
            centered = X_train[mask].astype(np.float64) - mu[c]
            Sigma += centered.T @ centered
        Sigma /= (train_size - C)
        Sigma += lam * np.eye(d, dtype=np.float64)

        # invert covariance
        try:
            Sigma_inv = np.linalg.inv(Sigma)
        except np.linalg.LinAlgError:
            continue

        # weights and biases
        W = Sigma_inv @ mu.T  # d x C
        b = np.zeros(C, dtype=np.float64)
        for c in range(C):
            b[c] = -0.5 * mu[c] @ W[:, c] + math.log(priors[c] + 1e-12)

        # validation accuracy
        scores = X_val.astype(np.float64) @ W + b  # n_val x C
        pred = scores.argmax(axis=1)
        acc = (pred == y_val).mean()
        if acc > best_acc:
            best_acc = acc
            best_lambda = lam

    # retrain on full data with best lambda
    mu = np.zeros((C, d), dtype=np.float64)
    priors = np.zeros(C, dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        cnt = mask.sum()
        mu[c] = X[mask].mean(axis=0)
        priors[c] = cnt / n

    Sigma = np.zeros((d, d), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        centered = X[mask].astype(np.float64) - mu[c]
        Sigma += centered.T @ centered
    Sigma /= (n - C)
    Sigma += best_lambda * np.eye(d, dtype=np.float64)

    Sigma_inv = np.linalg.inv(Sigma)
    W = Sigma_inv @ mu.T  # d x C
    b = np.zeros(C, dtype=np.float64)
    for c in range(C):
        b[c] = -0.5 * mu[c] @ W[:, c] + math.log(priors[c] + 1e-12)

    # store as float32 little-endian
    magic = 0x4C444101  # "LDA1"
    header = struct.pack("<4i", magic, d, C, 0)
    w_bytes = W.T.astype("<f4").tobytes()  # C x d
    b_bytes = b.astype("<f4").tobytes()    # C
    open(sys.argv[4], "wb").write(header + w_bytes + b_bytes)


if __name__ == "__main__":
    main()
```

```c
/* Linear Discriminant Analysis inference for label tasks.
 * ./infer weights.bin in.rec N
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
    if (nw < 16 || hd[0] != 0x4C444101) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * C * d + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 4);      // C x d
    const float *b = W + (long)C * d;              // C
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < d; j++) {
            float xj = (float)xi[j];
            for (int c = 0; c < C; c++) scores[c] += xj * W[(long)c * d + j];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```