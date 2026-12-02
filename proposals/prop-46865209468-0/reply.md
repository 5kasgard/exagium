```hypothesis
Family: label-lda (Linear Discriminant Analysis with shrinkage regularization).
Why: LDA captures pixel correlations through a shared covariance matrix, which is crucial for digit shapes where neighboring pixels co-vary. It reduces to a linear classifier with identical inference cost to label-linear (64*10 multiply-adds). Shrinkage tuned on the last 20% of train prevents overfitting on 2867 samples.
Failure: If dev accuracy does not exceed label-linear (0.9613) by at least 0.3%, the covariance structure adds insufficient signal over independent pixel modeling.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
SHRINKAGE_GRID = [0.0, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]

    # split: last 20% for tuning
    n_tune = n // 5
    n_train = n - n_tune
    idx_train = np.arange(n_train)
    idx_tune = np.arange(n_train, n)

    X_train, y_train = X[idx_train], y[idx_train]
    X_tune, y_tune = X[idx_tune], y[idx_tune]

    # standardize per feature on train portion
    mu = X_train.mean(axis=0).astype(np.float64)
    sd = X_train.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0

    def standardize(X_raw):
        return (X_raw.astype(np.float64) - mu) / sd

    Z_train = standardize(X_train)
    Z_tune = standardize(X_tune)

    # class priors
    priors = np.bincount(y_train, minlength=C).astype(np.float64) / n_train

    best_acc = -1.0
    best_shrink = SHRINKAGE_GRID[0]
    best_W = None
    best_b = None

    for shrink in SHRINKAGE_GRID:
        # pooled covariance
        Sigma = np.zeros((d, d), dtype=np.float64)
        for c in range(C):
            Zc = Z_train[y_train == c]
            if len(Zc) > 1:
                Sigma += Zc.T @ Zc
            elif len(Zc) == 1:
                Sigma += np.outer(Zc[0], Zc[0])
        Sigma /= (n_train - C) if n_train > C else 1.0

        # shrinkage: lambda * trace(Sigma)/d * I
        if shrink > 0:
            tau = shrink * np.trace(Sigma) / d
            Sigma.flat[::d+1] += tau

        # invert
        try:
            invSigma = np.linalg.inv(Sigma)
        except np.linalg.LinAlgError:
            invSigma = np.linalg.pinv(Sigma)

        # class means in standardized space
        mu_c = np.zeros((C, d), dtype=np.float64)
        for c in range(C):
            Zc = Z_train[y_train == c]
            if len(Zc) > 0:
                mu_c[c] = Zc.mean(axis=0)

        # linear weights and biases
        W = (invSigma @ mu_c.T).T.astype(np.float32)  # C x d
        b = np.zeros(C, dtype=np.float32)
        for c in range(C):
            b[c] = -0.5 * mu_c[c] @ invSigma @ mu_c[c] + math.log(priors[c])

        # evaluate on tune
        scores = Z_tune @ W.T + b
        pred = scores.argmax(axis=1)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_shrink = shrink
            best_W = W
            best_b = b

    # retrain on full data with best shrinkage
    mu_full = X.mean(axis=0).astype(np.float64)
    sd_full = X.std(axis=0).astype(np.float64)
    sd_full[sd_full == 0] = 1.0
    Z_full = (X.astype(np.float64) - mu_full) / sd_full

    priors_full = np.bincount(y, minlength=C).astype(np.float64) / n

    Sigma_full = np.zeros((d, d), dtype=np.float64)
    for c in range(C):
        Zc = Z_full[y == c]
        if len(Zc) > 1:
            Sigma_full += Zc.T @ Zc
        elif len(Zc) == 1:
            Sigma_full += np.outer(Zc[0], Zc[0])
    Sigma_full /= (n - C) if n > C else 1.0

    if best_shrink > 0:
        tau = best_shrink * np.trace(Sigma_full) / d
        Sigma_full.flat[::d+1] += tau

    try:
        invSigma_full = np.linalg.inv(Sigma_full)
    except np.linalg.LinAlgError:
        invSigma_full = np.linalg.pinv(Sigma_full)

    mu_c_full = np.zeros((C, d), dtype=np.float64)
    for c in range(C):
        Zc = Z_full[y == c]
        if len(Zc) > 0:
            mu_c_full[c] = Zc.mean(axis=0)

    W_final = (invSigma_full @ mu_c_full.T).T.astype(np.float32)
    b_final = np.zeros(C, dtype=np.float32)
    for c in range(C):
        b_final[c] = -0.5 * mu_c_full[c] @ invSigma_full @ mu_c_full[c] + math.log(priors_full[c])

    # write weights.bin
    # magic: 0x4C444131 ("LDA1"), d, C
    # float32: mean[d], std[d], W[C][d] (row-major), b[C]
    magic = 0x4C444131
    out = struct.pack("<3i", magic, d, C)
    out += mu_full.astype(np.float32).tobytes()
    out += sd_full.astype(np.float32).tobytes()
    out += W_final.tobytes()  # C*d
    out += b_final.tobytes()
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
    if (nw < 12 || hd[0] != 0x4C444131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    long expected = 12L + 4L * d * 2 + 4L * C * d + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *std = mean + d;
    const float *W = std + d;          // C x d row-major
    const float *b = W + (long)C * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xstd = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            xstd[j] = (xi[j] - mean[j]) / std[j];
        }
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            const float *Wc = W + (long)c * d;
            for (int j = 0; j < d; j++) {
                sum += xstd[j] * Wc[j];
            }
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```