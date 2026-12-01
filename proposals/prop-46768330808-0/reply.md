```hypothesis
Family: label-qda (regularized quadratic discriminant analysis). 
Why: optdigits pixels are ordinal counts; different digits likely have different covariance structures (e.g., stroke thickness variations). Linear models (label-linear) cannot capture this, while full QDA with ridge regularization on the covariance matrices can model elliptical decision boundaries. The 64-dimensional features and ~286 samples/class make regularized covariance estimation feasible. We tune the ridge parameter on the 20% tuning split (last 20% of train.in in file order) then retrain on all data.
Failure condition: dev accuracy ≤ 0.9613 (label-linear baseline).
```

```python
"""label-qda: regularized quadratic discriminant analysis for fixed-size byte items.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json
import math
import struct
import sys

import numpy as np

SEED = 1
# Regularization candidates (ridge added to diagonal of covariance)
LAMBDAS = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X_bytes.shape[0]

    # Use float64 for training numerics
    X = X_bytes.astype(np.float64)  # pixel counts 0..16

    # Split: last 20% for tuning (file order)
    tune_size = int(math.ceil(0.2 * n))
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    rng = np.random.default_rng(SEED)

    best_lambda = LAMBDAS[0]
    best_acc = -1.0
    best_mu = None
    best_Sinv = None
    best_logdet = None
    best_logprior = None

    for lam in LAMBDAS:
        # Compute class statistics on training split
        mu = np.zeros((C, d), dtype=np.float64)
        Sigma = np.zeros((C, d, d), dtype=np.float64)
        prior = np.zeros(C, dtype=np.float64)
        for c in range(C):
            Xc = X_train[y_train == c]
            n_c = Xc.shape[0]
            if n_c == 0:
                # fallback: use global stats
                mu[c] = X_train.mean(axis=0)
                Sigma[c] = np.cov(X_train.T) + lam * np.eye(d)
                prior[c] = 1.0 / C
                continue
            mu[c] = Xc.mean(axis=0)
            # biased covariance (MLE) then regularize
            centered = Xc - mu[c]
            Sigma[c] = (centered.T @ centered) / n_c
            Sigma[c] += lam * np.eye(d)
            prior[c] = n_c / X_train.shape[0]

        # Invert and log-determinant
        Sinv = np.zeros((C, d, d), dtype=np.float64)
        logdet = np.zeros(C, dtype=np.float64)
        for c in range(C):
            try:
                Sinv[c] = np.linalg.inv(Sigma[c])
                # log determinant via slogdet for stability
                _, ld = np.linalg.slogdet(Sigma[c])
                logdet[c] = ld
            except np.linalg.LinAlgError:
                # Should not happen with lam > 0, but fallback
                Sinv[c] = np.linalg.pinv(Sigma[c])
                _, ld = np.linalg.slogdet(Sigma[c] + 1e-6 * np.eye(d))
                logdet[c] = ld

        logprior = np.log(prior + 1e-12)

        # Evaluate on tuning split
        correct = 0
        for xi, yi in zip(X_tune, y_tune):
            scores = np.zeros(C, dtype=np.float64)
            for c in range(C):
                diff = xi - mu[c]
                # Mahalanobis distance: diff^T Sinv diff
                mahal = diff @ Sinv[c] @ diff
                scores[c] = -0.5 * mahal - 0.5 * logdet[c] + logprior[c]
            pred = int(np.argmax(scores))
            if pred == yi:
                correct += 1
        acc = correct / len(y_tune)
        if acc > best_acc:
            best_acc = acc
            best_lambda = lam
            best_mu = mu.copy()
            best_Sinv = Sinv.copy()
            best_logdet = logdet.copy()
            best_logprior = logprior.copy()

    # Retrain on full data with best_lambda
    mu = np.zeros((C, d), dtype=np.float64)
    Sigma = np.zeros((C, d, d), dtype=np.float64)
    prior = np.zeros(C, dtype=np.float64)
    for c in range(C):
        Xc = X[y == c]
        n_c = Xc.shape[0]
        if n_c == 0:
            mu[c] = X.mean(axis=0)
            Sigma[c] = np.cov(X.T) + best_lambda * np.eye(d)
            prior[c] = 1.0 / C
            continue
        mu[c] = Xc.mean(axis=0)
        centered = Xc - mu[c]
        Sigma[c] = (centered.T @ centered) / n_c
        Sigma[c] += best_lambda * np.eye(d)
        prior[c] = n_c / n

    Sinv = np.zeros((C, d, d), dtype=np.float64)
    logdet = np.zeros(C, dtype=np.float64)
    for c in range(C):
        Sinv[c] = np.linalg.inv(Sigma[c])
        _, ld = np.linalg.slogdet(Sigma[c])
        logdet[c] = ld
    logprior = np.log(prior + 1e-12)

    # Pack weights: magic, d, C, then per-class mu[d], Sinv[d*d], logdet, logprior (all float32)
    magic = 0x51444131  # "QDA1" little-endian
    header = struct.pack("<3i", magic, d, C)
    # Convert to float32 for storage
    mu32 = best_mu.astype(np.float32)
    Sinv32 = best_Sinv.astype(np.float32)
    logdet32 = best_logdet.astype(np.float32)
    logprior32 = best_logprior.astype(np.float32)

    out = bytearray()
    out += header
    for c in range(C):
        out += mu32[c].tobytes()
        out += Sinv32[c].tobytes()  # row-major d x d
        out += struct.pack("<f", logdet32[c])
        out += struct.pack("<f", logprior32[c])

    # Validate size
    expected = 12 + C * (d * 4 + d * d * 4 + 4 + 4)
    if len(out) != expected:
        raise RuntimeError(f"Weight size mismatch: {len(out)} != {expected}")

    with open(sys.argv[4], "wb") as f:
        f.write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-qda inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixel counts). Output: one byte class index.
 * Weights format: magic(0x51444131), d, C; then per class: mu[d], Sinv[d*d] (row-major), logdet, logprior (all float32). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hdr = (int32_t *)wbuf;
    if (hdr[0] != 0x51444131) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], C = hdr[2];
    if (d <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }

    size_t per_class = (size_t)d * 4 + (size_t)d * d * 4 + 4 + 4;
    long expected = 12 + (long)C * (long)per_class;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(wbuf + 12);
    float **mu = malloc(C * sizeof(float *));
    float **Sinv = malloc(C * sizeof(float *));
    float *logdet = malloc(C * sizeof(float));
    float *logprior = malloc(C * sizeof(float));
    for (int c = 0; c < C; c++) {
        mu[c] = (float *)ptr; ptr += d;
        Sinv[c] = (float *)ptr; ptr += d * d;
        logdet[c] = *ptr++; logprior[c] = *ptr++;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *diff = malloc(d * sizeof(float));
    float *tmp = malloc(d * sizeof(float));  // for Sinv * diff

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Convert input bytes to float (pixel counts 0..16)
        for (int j = 0; j < d; j++) diff[j] = (float)xi[j];

        float best_score = -1e30f;
        unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            // diff = xi - mu[c]
            for (int j = 0; j < d; j++) diff[j] -= mu[c][j];
            // tmp = Sinv[c] * diff
            for (int r = 0; r < d; r++) {
                float sum = 0.0f;
                const float *row = Sinv[c] + (size_t)r * d;
                for (int col = 0; col < d; col++) sum += row[col] * diff[col];
                tmp[r] = sum;
            }
            // mahal = diff^T * tmp
            float mahal = 0.0f;
            for (int j = 0; j < d; j++) mahal += diff[j] * tmp[j];
            // restore diff for next class (add back mu)
            for (int j = 0; j < d; j++) diff[j] += mu[c][j];

            float score = -0.5f * mahal - 0.5f * logdet[c] + logprior[c];
            if (score > best_score) {
                best_score = score;
                best_class = (unsigned char)c;
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```