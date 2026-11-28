```hypothesis
We propose a Gaussian Naive Bayes model with precomputed log-likelihood tables for each pixel value (0–16). This generative model suits the optdigits task where pixel counts are conditionally independent given the digit class. It requires no iterative training, is fully deterministic, and has extremely fast inference (only table lookups and additions). We expect it to beat label-linear (0.9613) and approach label-mlp16 (0.9770) with lower CPU cost. If dev accuracy is below 0.96, the model is insufficient.
```

```python
"""Gaussian Naive Bayes with precomputed log-likelihood tables for ordinal features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic, single-threaded, uses only stdlib and numpy.
Weights format: magic 0x4E424159, d, C; float32 log_prior[C]; float32 table[C][d][17] (values 0..16)."""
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

    # Tuning split: last 20% in file order
    tune_start = int(n * 0.8)
    idx_all = np.arange(n)
    idx_train, idx_tune = idx_all[:tune_start], idx_all[tune_start:]
    X_train, y_train = X[idx_train], y[idx_train]
    X_tune, y_tune = X[idx_tune], y[idx_tune]

    # Hyperparameter: variance smoothing epsilon
    epsilons = [1e-9, 1e-6, 1e-4, 1e-3, 1e-2, 0.1, 0.5]
    best_eps, best_acc = epsilons[0], -1.0

    for eps in epsilons:
        # Train on train-tune
        log_prior, table = train_nb(X_train, y_train, d, C, eps)
        # Evaluate on tune
        acc = evaluate_nb(X_tune, y_tune, log_prior, table, d, C)
        if acc > best_acc:
            best_acc, best_eps = acc, eps

    # Retrain on all data with best epsilon
    log_prior, table = train_nb(X, y, d, C, best_eps)

    # Write weights
    magic = 0x4E424159  # 'NABY' in little-endian
    header = struct.pack("<3i", magic, d, C)
    prior_bytes = log_prior.astype(np.float32).tobytes()
    table_bytes = table.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(header + prior_bytes + table_bytes)


def train_nb(X, y, d, C, eps):
    n = X.shape[0]
    log_prior = np.zeros(C, dtype=np.float64)
    table = np.zeros((C, d, 17), dtype=np.float64)  # values 0..16

    for c in range(C):
        Xc = X[y == c]
        cnt = Xc.shape[0]
        log_prior[c] = math.log(cnt / n) if cnt > 0 else -1e30
        if cnt == 0:
            mean = np.zeros(d, dtype=np.float64)
            var = np.ones(d, dtype=np.float64)
        else:
            mean = Xc.mean(axis=0, dtype=np.float64)
            var = Xc.var(axis=0, dtype=np.float64) + eps
        # Precompute log likelihood for each feature and pixel value 0..16
        for j in range(d):
            v = np.arange(17, dtype=np.float64)
            # log N(v | mean, var) = -0.5*log(2*pi*var) - 0.5*(v-mean)^2/var
            table[c, j, :] = -0.5 * np.log(2 * math.pi * var[j]) - 0.5 * (v - mean[j]) ** 2 / var[j]
    return log_prior, table


def evaluate_nb(X, y, log_prior, table, d, C):
    n = X.shape[0]
    correct = 0
    for i in range(n):
        scores = log_prior.copy()
        xi = X[i]
        for c in range(C):
            for j in range(d):
                v = xi[j]
                if v <= 16:
                    scores[c] += table[c, j, v]
        pred = np.argmax(scores)
        if pred == y[i]:
            correct += 1
    return correct / n


if __name__ == "__main__":
    main()
```

```c
/* Gaussian Naive Bayes inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixel counts 0..16). Output: one byte class (0..9). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x4E424159) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], C = hdr[2];
    if (d != 64 || C != 10) { fprintf(stderr, "unexpected d=%d C=%d\n", d, C); return 3; }
    long expected = 12L + (long)C * 4 + (long)C * d * 17 * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *log_prior = (const float *)(wb + 12);
    const float *table = (const float *)(wb + 12 + (long)C * 4);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float best_score = -1e30f;
        unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            float score = log_prior[c];
            const float *tc = table + (long)c * d * 17;
            for (int j = 0; j < d; j++) {
                int v = xi[j];
                if (v > 16) v = 16;  // clamp just in case
                score += tc[(long)j * 17 + v];
            }
            if (score > best_score) {
                best_score = score;
                best_class = (unsigned char)c;
            }
        }
        out_byte = best_class;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```