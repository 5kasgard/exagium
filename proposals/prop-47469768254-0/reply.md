```hypothesis
We propose a categorical Naive Bayes family (label-nb) for the optdigits task. Each pixel (0..16) is treated as an independent ordinal feature per class with Laplace smoothing. This matches the data generation (discrete pixel counts) and is known to work well on UCI optdigits. It should exceed label-linear's 0.9613 accuracy because it models per-class feature distributions non-linearly, while inference is just a sum of log-probabilities – far cheaper than a linear layer. Success: dev accuracy >0.962 with instruction count below label-linear's 5058 Ir/item. Failure: accuracy ≤0.95 or cost ≥ label-linear.
```

```python
"""Categorical Naive Bayes for ordinal byte features (label-nb).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Chooses Laplace alpha on last 20% of train.in,
then trains on all data. Weights format: magic 0x4E424159, int32 C, d, V; float32
class_log_prior[C]; float32 feature_log_prob[C, d, V] (row-major)."""
import json, math, struct, sys

import numpy as np

SEED = 1
ALPHAS = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
MAGIC = 0x4E424159  # 'BAYN' in little-endian ASCII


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
    V = 17  # values 0..16

    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    n = X.shape[0]

    # split: last 20% for tuning
    tune_size = int(0.2 * n)
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)

    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    rng = np.random.default_rng(SEED)

    best_alpha = ALPHAS[0]
    best_acc = -1.0

    for alpha in ALPHAS:
        # train on train split
        class_count = np.zeros(C, dtype=np.int64)
        feature_count = np.zeros((C, d, V), dtype=np.int64)
        for i in range(len(y_train)):
            c = y_train[i]
            class_count[c] += 1
            for j in range(d):
                v = X_train[i, j]
                feature_count[c, j, v] += 1

        # compute log probs
        class_log_prior = np.log((class_count + alpha) / (class_count.sum() + C * alpha))
        feature_log_prob = np.log((feature_count + alpha) / (class_count[:, None, None] + V * alpha))

        # evaluate on tune split
        correct = 0
        for i in range(len(y_tune)):
            scores = class_log_prior.copy()
            for j in range(d):
                v = X_tune[i, j]
                scores += feature_log_prob[:, j, v]
            pred = np.argmax(scores)
            if pred == y_tune[i]:
                correct += 1
        acc = correct / len(y_tune)
        if acc > best_acc:
            best_acc = acc
            best_alpha = alpha

    # retrain on all data with best_alpha
    class_count = np.zeros(C, dtype=np.int64)
    feature_count = np.zeros((C, d, V), dtype=np.int64)
    for i in range(n):
        c = y[i]
        class_count[c] += 1
        for j in range(d):
            v = X[i, j]
            feature_count[c, j, v] += 1

    class_log_prior = np.log((class_count + best_alpha) / (class_count.sum() + C * best_alpha)).astype(np.float32)
    feature_log_prob = np.log((feature_count + best_alpha) / (class_count[:, None, None] + V * best_alpha)).astype(np.float32)

    # write weights.bin
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<Iiii", MAGIC, C, d, V))
        f.write(class_log_prior.tobytes())
        f.write(feature_log_prob.tobytes())


if __name__ == "__main__":
    main()
```

```c
/* Categorical Naive Bayes inference (label-nb).
 * ./infer weights.bin in.rec N
 * Input record: d bytes (pixels 0..16). Output: one byte class index.
 * Weights format: magic 0x4E424159, int32 C, d, V; float32 class_log_prior[C];
 * float32 feature_log_prob[C][d][V] (row-major). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x4E424159) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int C = hd[1], d = hd[2], V = hd[3];
    if (C < 1 || C > 256 || d != 64 || V != 17) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + (size_t)C * 4 + (size_t)C * d * V * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *class_log_prior = (const float *)(hd + 4);
    const float *feature_log_prob = class_log_prior + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(scores, class_log_prior, C * sizeof(float));
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *src = feature_log_prob + ((size_t)C * d * 0 + (size_t)C * j + 0) * V; // wrong indexing
        }
        // Correct indexing: feature_log_prob[class][j][v] = feature_log_prob[(class * d + j) * V + v]
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            for (int c = 0; c < C; c++) {
                scores[c] += feature_log_prob[((size_t)c * d + j) * V + v];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```