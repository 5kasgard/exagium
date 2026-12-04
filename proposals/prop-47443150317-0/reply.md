```hypothesis
Family: label-lda (Linear Discriminant Analysis with ridge regularization).
Why: LDA models each class as a Gaussian with a shared covariance, yielding a linear decision boundary. On optdigits (64 ordinal pixels, 2867 training samples), the Gaussian assumption is reasonable and LDA often matches or exceeds discriminative logistic regression (label-linear) when the covariance is well-conditioned. We tune the ridge parameter on the held-out 20% tuning split to maximize accuracy, then train on all data. Inference is identical to label-linear (a linear dot product), so CPU cost is the same; the goal is to beat 0.9613 dev accuracy.
Failure: If dev accuracy ≤ 0.9613 (label-linear's score) or if the weights format diverges from the validated linear layout, the candidate does not meet the goal.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
LAMBDAS = [1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    # Tuning split: last 20% in file order
    tune_size = n // 5
    train_idx = slice(0, n - tune_size)
    tune_idx = slice(n - tune_size, n)

    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    best_lambda = LAMBDAS[0]
    best_acc = -1.0

    for lam in LAMBDAS:
        # Class means and priors
        means = np.zeros((C, d), dtype=np.float64)
        priors = np.zeros(C, dtype=np.float64)
        for c in range(C):
            mask = (y_train == c)
            if not np.any(mask):
                continue
            Xc = X_train[mask].astype(np.float64)
            means[c] = Xc.mean(axis=0)
            priors[c] = mask.sum() / len(y_train)

        # Pooled covariance (unbiased)
        cov = np.zeros((d, d), dtype=np.float64)
        for c in range(C):
            mask = (y_train == c)
            if not np.any(mask):
                continue
            Xc = X_train[mask].astype(np.float64)
            diff = Xc - means[c]
            cov += diff.T @ diff
        cov /= (len(y_train) - C)

        # Ridge regularization
        cov_reg = cov + lam * np.eye(d)
        try:
            cov_inv = np.linalg.inv(cov_reg)
        except np.linalg.LinAlgError:
            continue

        # Linear discriminant weights and biases
        W = cov_inv @ means.T  # (d, C)
        b = np.zeros(C, dtype=np.float64)
        for c in range(C):
            b[c] = -0.5 * means[c] @ W[:, c] + math.log(priors[c] + 1e-12)

        # Evaluate on tuning split
        scores = X_tune.astype(np.float64) @ W + b
        pred = scores.argmax(axis=1)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_lambda = lam

    # Retrain on all data with best lambda
    means = np.zeros((C, d), dtype=np.float64)
    priors = np.zeros(C, dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        if not np.any(mask):
            continue
        Xc = X[mask].astype(np.float64)
        means[c] = Xc.mean(axis=0)
        priors[c] = mask.sum() / len(y)

    cov = np.zeros((d, d), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        if not np.any(mask):
            continue
        Xc = X[mask].astype(np.float64)
        diff = Xc - means[c]
        cov += diff.T @ diff
    cov /= (n - C)

    cov_reg = cov + best_lambda * np.eye(d)
    cov_inv = np.linalg.inv(cov_reg)
    W = cov_inv @ means.T
    b = np.zeros(C, dtype=np.float64)
    for c in range(C):
        b[c] = -0.5 * means[c] @ W[:, c] + math.log(priors[c] + 1e-12)

    # Build lookup table T[j, v, c] = v * W[j, c] for v in 0..255
    T = np.zeros((d, 256, C), dtype=np.float32)
    for j in range(d):
        for c in range(C):
            T[j, :, c] = np.arange(256, dtype=np.float32) * W[j, c]
    b1 = b.astype(np.float32)

    # Write weights in the same format as label-linear (magic, d, H=0, C, T, b1)
    magic = 0x54424C31
    H = 0
    out = struct.pack("<4i", magic, d, H, C)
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