```hypothesis
Family: label-nb (Naive Bayes with per-feature Lidstone smoothing). Adult's 14 tabular features (6 ordinal quantile-binned, 8 categorical) suit NB's conditional independence assumption; it adds a different inductive bias vs linear/logistic models. Training tunes smoothing alpha on the last 20% of train.in, then retrains on all data. Inference uses only 28 log-prob additions per item (14 features × 2 classes). Failure: dev accuracy < 0.850 or Ir/item > 500.
```
```python
"""Naive Bayes for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encoding: per-feature (0-255) log-likelihood tables with Lidstone smoothing.
Weights format: magic 0x4E424159, d, C, reserved, reserved; float32 alpha, log_prior[C], log_likelihood[d][256][C]."""
import json, struct, sys

import numpy as np

SEED = 1
ALPHA_CANDIDATES = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]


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
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(X_bytes)
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(n, d)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)

    # Split for tuning: last 20% in file order
    split = int(n * 0.8)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    # Count on train split
    counts = np.zeros((d, 256, C), dtype=np.int64)
    for i in range(len(X_train)):
        xi = X_train[i]
        yi = y_train[i]
        for j in range(d):
            counts[j, xi[j], yi] += 1

    best_alpha = ALPHA_CANDIDATES[0]
    best_acc = -1.0

    for alpha in ALPHA_CANDIDATES:
        # Compute log-likelihoods with Lidstone smoothing
        class_counts = counts.sum(axis=1)  # [d, C]
        denom = class_counts[:, None, :] + 256 * alpha  # [d, 1, C]
        log_lik = np.log((counts + alpha) / denom).astype(np.float32)  # [d, 256, C]

        # Log prior
        prior_counts = np.bincount(y_train, minlength=C)
        log_prior = np.log((prior_counts + alpha) / (len(y_train) + C * alpha)).astype(np.float32)

        # Evaluate on tune split
        correct = 0
        for i in range(len(X_tune)):
            scores = log_prior.copy()
            xi = X_tune[i]
            for j in range(d):
                scores += log_lik[j, xi[j]]
            pred = int(np.argmax(scores))
            if pred == y_tune[i]:
                correct += 1
        acc = correct / len(X_tune)
        if acc > best_acc:
            best_acc = acc
            best_alpha = alpha

    # Retrain on all data with best_alpha
    counts = np.zeros((d, 256, C), dtype=np.int64)
    for i in range(n):
        xi = X[i]
        yi = y[i]
        for j in range(d):
            counts[j, xi[j], yi] += 1

    class_counts = counts.sum(axis=1)
    denom = class_counts[:, None, :] + 256 * best_alpha
    log_lik = np.log((counts + best_alpha) / denom).astype(np.float32)
    prior_counts = np.bincount(y, minlength=C)
    log_prior = np.log((prior_counts + best_alpha) / (n + C * best_alpha)).astype(np.float32)

    # Write weights
    magic = 0x4E424159  # "NBAY"
    out = struct.pack("<5i", magic, d, C, 0, 0)
    out += struct.pack("<f", best_alpha)
    out += log_prior.astype("<f4").tobytes()
    out += log_lik.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Naive Bayes for label tasks with fixed-size byte items: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class. */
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
    if (nw < 24 || hd[0] != 0x4E424159) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d < 1 || d > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    float alpha = *(float *)(hd + 5);
    const float *log_prior = (const float *)(hd + 6);
    const float *log_lik = log_prior + C;
    long expected = 24 + 4L * C + 4L * d * 256 * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = log_prior[c];
        for (int j = 0; j < d; j++) {
            const float *lik = log_lik + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += lik[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```