```hypothesis
Family: label-lda (Linear Discriminant Analysis with ridge regularization).
Why: OPTDIGITS has 64 ordinal pixel-count features (0–16) with strong inter-pixel correlations. LDA models each class as a Gaussian with a shared covariance matrix, yielding a linear classifier that exploits these correlations. Unlike label-linear (logistic regression), LDA uses the pooled covariance to weight features optimally. With ridge regularization (tuned on the last 20% of train.in), it should exceed label-linear's 0.9613 accuracy while keeping identical inference cost (64×256×10 lookup table + bias).
Failure: If dev accuracy ≤ 0.9613, the covariance structure does not help beyond logistic regression.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
RNG = np.random.default_rng(SEED)
# Ridge regularization grid for λ (added to diagonal of pooled covariance)
LAMBDA_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 0.5, 1.0, 10.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def zscore_encode(X, means, stds):
    """X: (n, d) uint8 -> (n, d) float32 z-scored using precomputed means/stds."""
    return ((X.astype(np.float32) - means) / stds).astype(np.float32)


def lda_weights(Z, y, C, lam):
    """Compute LDA weights W (d, C) and bias b (C) from z-scored data Z (n, d)."""
    n, d = Z.shape
    # Class priors and means
    pi = np.zeros(C, np.float64)
    mu = np.zeros((C, d), np.float64)
    for c in range(C):
        mask = (y == c)
        pi[c] = mask.sum()
        mu[c] = Z[mask].mean(axis=0)
    pi /= n
    # Pooled covariance
    Sigma = np.zeros((d, d), np.float64)
    for c in range(C):
        Zc = Z[y == c] - mu[c]
        Sigma += Zc.T @ Zc
    Sigma /= (n - C)
    # Ridge regularization
    Sigma_reg = Sigma + lam * np.eye(d, dtype=np.float64)
    # Invert
    Sigma_inv = np.linalg.inv(Sigma_reg)
    # Discriminant weights and biases
    W = (Sigma_inv @ mu.T).astype(np.float32)          # (d, C)
    b = np.zeros(C, np.float32)
    for c in range(C):
        b[c] = -0.5 * mu[c] @ Sigma_inv @ mu[c] + math.log(pi[c] + 1e-12)
    return W, b


def accuracy(W, b, Z, y):
    scores = Z @ W + b
    pred = scores.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]

    # Tuning split: last 20% in file order
    split = int(0.8 * n)
    idx_tr, idx_tune = np.arange(split), np.arange(split, n)

    # Compute per-feature mean/std on training portion only (for tuning)
    means_tr = X[idx_tr].mean(axis=0).astype(np.float32)
    stds_tr = X[idx_tr].std(axis=0).astype(np.float32)
    stds_tr[stds_tr == 0] = 1.0

    Z_tr = zscore_encode(X[idx_tr], means_tr, stds_tr)
    Z_tune = zscore_encode(X[idx_tune], means_tr, stds_tr)
    y_tr, y_tune = y[idx_tr], y[idx_tune]

    # Grid search λ
    best_lam, best_acc = LAMBDA_GRID[0], -1.0
    for lam in LAMBDA_GRID:
        W, b = lda_weights(Z_tr, y_tr, C, lam)
        acc = accuracy(W, b, Z_tune, y_tune)
        if acc > best_acc:
            best_acc, best_lam = acc, lam

    # Retrain on all data with best λ
    means_all = X.mean(axis=0).astype(np.float32)
    stds_all = X.std(axis=0).astype(np.float32)
    stds_all[stds_all == 0] = 1.0
    Z_all = zscore_encode(X, means_all, stds_all)
    W, b = lda_weights(Z_all, y, C, best_lam)

    # Build per-feature lookup tables T[j][v] = zscore(j, v) * W[j, :]
    # zscore for each feature j and byte value v: (v - mean_j) / std_j
    T = np.zeros((d, 256, C), dtype=np.float32)
    for j in range(d):
        zvals = (np.arange(256, dtype=np.float32) - means_all[j]) / stds_all[j]
        T[j] = zvals[:, None] * W[j, None, :]

    # Write weights.bin in the same format as label-linear (magic, d, H=0, C, T, b)
    magic = 0x54424C31
    H = 0
    out = struct.pack("<4i", magic, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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