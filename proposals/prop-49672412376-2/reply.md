```hypothesis
We propose a Naive Bayes family (label-nbayes) that treats each of the 14 byte features as categorical with Laplace smoothing. Naive Bayes is extremely fast at inference (only additions and table lookups) and often competitive on tabular data with binned features like Adult. We expect it to match or slightly beat label-linear's 0.8524 accuracy at a lower instruction cost (target < 700 Ir/item). If dev accuracy falls below 0.85, the model does not meet the goal.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
ALPHAS = [0.1, 0.5, 1.0, 2.0, 5.0]  # smoothing values to try on tuning split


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
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    best_alpha = ALPHAS[0]
    best_acc = -1.0

    for alpha in ALPHAS:
        # count on training portion
        counts = np.zeros((C, d, 256), dtype=np.int64)
        np.add.at(counts, (y_train, np.arange(d)[None, :].repeat(len(y_train), axis=0).ravel(), X_train.ravel()), 1)
        counts += alpha
        # log probabilities
        log_prob = np.log(counts / counts.sum(axis=2, keepdims=True)).astype(np.float32)
        class_counts = np.bincount(y_train, minlength=C) + alpha * d * 256
        log_prior = np.log(class_counts / class_counts.sum()).astype(np.float32)

        # evaluate on tuning split
        scores = log_prior[None, :] + np.sum(log_prob[:, np.arange(d), X_tune.T], axis=0).T  # (n_tune, C)
        pred = np.argmax(scores, axis=1)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_alpha = alpha

    # retrain on full data with best_alpha
    counts = np.zeros((C, d, 256), dtype=np.int64)
    np.add.at(counts, (y, np.arange(d)[None, :].repeat(n, axis=0).ravel(), X.ravel()), 1)
    counts += best_alpha
    log_prob = np.log(counts / counts.sum(axis=2, keepdims=True)).astype(np.float32)
    class_counts = np.bincount(y, minlength=C) + best_alpha * d * 256
    log_prior = np.log(class_counts / class_counts.sum()).astype(np.float32)

    # write weights.bin
    magic = 0x4E424159  # 'NBAY'
    out = struct.pack("<4i", magic, d, C, 0)  # last int reserved
    out += log_prior.tobytes()
    out += log_prob.tobytes()  # shape (C, d, 256) row-major
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Naive Bayes for label tasks: ./infer weights.bin in.rec N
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4E424159) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + (size_t)C * sizeof(float) + (size_t)C * d * 256 * sizeof(float);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return; }

    const float *log_prior = (const float *)(hd + 4);
    const float *log_prob = log_prior + C;  // [C][d][256]
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = log_prior[c];
        for (int j = 0; j < d; j++) {
            const float *lp = log_prob + ((size_t)j * 256 + xi[j]) * C;  // Wait: layout is [C][d][256] -> log_prob[c][j][v]
            // Actually we stored as C * d * 256 row-major: c major, then j, then v.
            // So index = (c * d + j) * 256 + v.
            // We'll compute per class inside loop.
        }
        // Better: loop over classes and accumulate
        for (int c = 0; c < C; c++) {
            const float *lp_c = log_prob + ((size_t)c * d * 256);
            for (int j = 0; j < d; j++) {
                scores[c] += lp_c[j * 256 + xi[j]];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```