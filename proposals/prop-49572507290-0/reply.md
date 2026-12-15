```hypothesis
Family: label-lda (Linear Discriminant Analysis with covariance shrinkage). The 8×8 optdigits pixels are roughly Gaussian per class; LDA's shared-covariance quadratic discriminant reduces to a linear rule that often outperforms logistic regression on small, low-dimensional data. We tune the shrinkage intensity λ on the held-out 20% tuning split (last 20% of train.in) to regularize the 64×64 covariance, then retrain on all 2867 samples. If dev accuracy does not exceed label-linear's 0.9613, the Gaussian assumption is too violated for this dataset.
```
```python
"""label-lda: Linear Discriminant Analysis with shrinkage for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic, single-threaded, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SHRINK_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def zscore_fit(X):
    """Return mean, std (with 1.0 floor) for each column."""
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    return mu, sd


def zscore_apply(X, mu, sd):
    return (X - mu) / sd


def lda_weights(Z, y, C, shrink):
    """Compute LDA weights (W1: d x C) and biases (b1: C) on z-scored data Z."""
    n, d = Z.shape
    classes = np.arange(C)
    # Class priors and means
    pi = np.zeros(C, dtype=np.float64)
    mu_c = np.zeros((C, d), dtype=np.float64)
    for c in classes:
        mask = (y == c)
        n_c = mask.sum()
        pi[c] = n_c / n
        mu_c[c] = Z[mask].mean(axis=0) if n_c > 0 else 0.0
    # Pooled covariance
    cov = np.zeros((d, d), dtype=np.float64)
    for c in classes:
        mask = (y == c)
        Z_c = Z[mask] - mu_c[c]
        cov += Z_c.T @ Z_c
    cov /= (n - C)
    # Shrinkage towards diagonal
    if shrink > 0:
        diag = np.diag(np.diag(cov))
        cov = (1 - shrink) * cov + shrink * diag
    # Invert (use pinv for shrink=0)
    try:
        inv_cov = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        inv_cov = np.linalg.pinv(cov)
    # Discriminant weights and biases
    W1 = (inv_cov @ mu_c.T).T.astype(np.float32)  # C x d -> transpose to d x C
    W1 = W1.T  # now d x C
    b1 = np.zeros(C, dtype=np.float32)
    for c in classes:
        b1[c] = -0.5 * mu_c[c] @ inv_cov @ mu_c[c] + math.log(pi[c] + 1e-12)
    return W1, b1


def accuracy(Z, y, W1, b1):
    scores = Z @ W1 + b1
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
    tune_size = n // 5
    train_idx = slice(0, n - tune_size)
    tune_idx = slice(n - tune_size, n)

    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    # Fit z-score on training split
    mu, sd = zscore_fit(X_train.astype(np.float64))
    Z_train = zscore_apply(X_train.astype(np.float64), mu, sd).astype(np.float32)
    Z_tune = zscore_apply(X_tune.astype(np.float64), mu, sd).astype(np.float32)

    # Grid search over shrinkage
    best_shrink, best_acc = 0.0, -1.0
    for shrink in SHRINK_GRID:
        W1, b1 = lda_weights(Z_train, y_train, C, shrink)
        acc = accuracy(Z_tune, y_tune, W1, b1)
        if acc > best_acc:
            best_acc, best_shrink = acc, shrink

    # Retrain on full data with best shrinkage
    mu_full, sd_full = zscore_fit(X.astype(np.float64))
    Z_full = zscore_apply(X.astype(np.float64), mu_full, sd_full).astype(np.float32)
    W1, b1 = lda_weights(Z_full, y, C, best_shrink)

    # Build per-byte encoding tables (ordinal only for optdigits)
    enc = []
    for j in range(d):
        v = np.arange(256, dtype=np.float64)
        enc.append(((v - mu_full[j]) / sd_full[j])[:, None].astype(np.float32))  # 256 x 1

    # Build lookup tables T: for each byte j, T[j][v] = enc[j][v] * W1[j, :]  -> 256 x C
    T_list = []
    for j, E in enumerate(enc):
        T_list.append(E @ W1[j:j+1, :])  # 256 x C
    T = np.stack(T_list, axis=0).astype("<f4")  # d x 256 x C

    # Pack weights.bin: magic, d, H=0, C, T, b1
    out = struct.pack("<4i", 0x54424C31, d, 0, C)
    out += T.tobytes()
    out += b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). Format: see train.py. */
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