```hypothesis
A multinomial Naive Bayes family (label-naivebayes) with Laplace smoothing tuned on the 20% tuning split.
The 8x8 optdigits pixels are treated as 64 independent categorical features (values 0–16).
Naive Bayes is extremely fast at inference (only additions and comparisons) and often competitive on this dataset.
If dev accuracy is below 0.96 or inference cost exceeds label-linear, the family does not meet its goals.
```

```python
"""Naive Bayes for label tasks with fixed-size byte items (ordinal 0..16).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic, single thread, uses tuning split (last 20%) to pick smoothing alpha."""
import json, math, struct, sys

import numpy as np

ALPHAS = [0.1, 0.5, 1.0, 2.0]  # smoothing candidates
SEED = 1  # not used but kept for determinism


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_nb(X, y, C, V, alpha):
    """Return log_prior[C], log_prob[d][V][C] as float32."""
    n, d = X.shape
    # counts[class][pixel][value]
    counts = np.zeros((C, d, V), dtype=np.int64)
    class_counts = np.zeros(C, dtype=np.int64)
    for i in range(n):
        c = y[i]
        class_counts[c] += 1
        for j in range(d):
            v = X[i, j]
            counts[c, j, v] += 1
    # smoothing
    counts += alpha
    # normalize per class per pixel
    totals = counts.sum(axis=2, keepdims=True)  # (C, d, 1)
    probs = counts / totals  # (C, d, V)
    log_prob = np.log(probs).astype(np.float32)  # (C, d, V)
    # transpose to (d, V, C) for inference locality
    log_prob = np.transpose(log_prob, (1, 2, 0))
    # priors
    prior = class_counts / n
    log_prior = np.log(prior).astype(np.float32)
    return log_prior, log_prob


def evaluate(X, y, log_prior, log_prob):
    n, d = X.shape
    C = log_prior.shape[0]
    correct = 0
    for i in range(n):
        scores = log_prior.copy()
        for j in range(d):
            v = X[i, j]
            scores += log_prob[j, v, :]
        pred = np.argmax(scores)
        if pred == y[i]:
            correct += 1
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    V = 17  # values 0..16 inclusive

    n = X.shape[0]
    tune_size = n // 5
    train_X, train_y = X[:-tune_size], y[:-tune_size]
    tune_X, tune_y = X[-tune_size:], y[-tune_size:]

    best_alpha = ALPHAS[0]
    best_acc = -1.0
    for alpha in ALPHAS:
        log_prior, log_prob = train_nb(train_X, train_y, C, V, alpha)
        acc = evaluate(tune_X, tune_y, log_prior, log_prob)
        if acc > best_acc:
            best_acc = acc
            best_alpha = alpha

    # retrain on all data
    log_prior, log_prob = train_nb(X, y, C, V, best_alpha)

    # write weights.bin
    # magic: 0x4E424159 ('NBay' in little-endian ASCII)
    magic = 0x4E424159
    header = struct.pack("<4i", magic, d, C, V)
    out = header + log_prior.tobytes() + log_prob.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Naive Bayes inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes (0..16); output is one byte class (0..9). */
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
    if (nw < 16 || hd[0] != 0x4E424159) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], V = hd[3];
    if (C < 1 || C > 256 || d < 1 || V < 1) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16L + 4L * C + 4L * d * V * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *log_prior = (const float *)(hd + 4);
    const float *log_prob = log_prior + C;  // layout [d][V][C]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(scores, log_prior, C * sizeof(float));
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            if (v >= V) v = V - 1;  // clamp just in case
            const float *lp = log_prob + ((long)j * V + v) * C;
            for (int c = 0; c < C; c++) scores[c] += lp[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```