```hypothesis
Propose a "label-nbayes" family: a multinomial naive Bayes classifier treating each byte as a categorical feature with 256 possible values, using Laplace smoothing (alpha tuned on the last 20% of train.in). This model is extremely fast at inference (only additions and table lookups) and has a small memory footprint (~655 KiB weights). It should perform well on optdigits because the pixel values are naturally discrete and the naive Bayes assumption is reasonable for handwritten digits. If dev accuracy is not above 0.9613 (label-linear) or inference cost exceeds label-linear, the hypothesis fails.
```

```python
"""Multinomial Naive Bayes for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic: fixed seed, single thread. Chooses Laplace smoothing alpha on tuning split (last 20%),
then trains on all data. Exports log-prior and log-prob tables."""
import json, math, struct, sys

import numpy as np

# hyperparameter grid for Laplace smoothing alpha
ALPHAS = [0.1, 0.5, 1.0, 2.0, 5.0]
SEED = 1  # for any potential shuffling (not used here but kept for determinism)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_nb(X, y, C, alpha):
    """Return log_prior (C,) and log_prob (C, d, 256) as float32."""
    n, d = X.shape
    # counts[class, feature, value]
    counts = np.zeros((C, d, 256), dtype=np.int64)
    class_counts = np.zeros(C, dtype=np.int64)
    for c in range(C):
        mask = (y == c)
        class_counts[c] = mask.sum()
        if class_counts[c] == 0:
            continue
        Xc = X[mask]
        # accumulate counts per feature per value
        for j in range(d):
            vals = Xc[:, j]
            # bincount for each feature
            counts[c, j] += np.bincount(vals, minlength=256)
    # smoothing
    denom = class_counts[:, None, None] + 256 * alpha  # (C,1,1)
    num = counts + alpha
    log_prob = np.log(num / denom).astype(np.float32)
    log_prior = np.log(class_counts / n).astype(np.float32)
    return log_prior, log_prob


def eval_nb(X, y, log_prior, log_prob):
    n, d = X.shape
    C = log_prior.shape[0]
    scores = np.zeros((n, C), dtype=np.float32)
    scores += log_prior
    for j in range(d):
        scores += log_prob[:, j, X[:, j]]
    preds = scores.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    # split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    best_alpha = ALPHAS[0]
    best_acc = -1.0
    for alpha in ALPHAS:
        log_prior, log_prob = train_nb(X_tr, y_tr, C, alpha)
        acc = eval_nb(X_tune, y_tune, log_prior, log_prob)
        if acc > best_acc:
            best_acc = acc
            best_alpha = alpha

    # retrain on all data with best alpha
    log_prior, log_prob = train_nb(X, y, C, best_alpha)

    # write weights.bin
    # magic: 0x4E424159 ('NBAY')
    # d (int32), C (int32), log_prior (C float32), log_prob (C*d*256 float32)
    out = struct.pack("<Iii", 0x4E424159, d, C)
    out += log_prior.astype("<f4").tobytes()
    out += log_prob.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Multinomial Naive Bayes inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights format: uint32 magic 0x4E424159, int32 d, int32 C, float32 log_prior[C], float32 log_prob[C][d][256]. */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wbuf[0] | wbuf[1] << 8 | wbuf[2] << 16 | (uint32_t)wbuf[3] << 24;
    if (magic != 0x4E424159) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t d = *(int32_t*)(wbuf + 4);
    int32_t C = *(int32_t*)(wbuf + 8);
    if (d <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12L + (long)C * 4 + (long)C * d * 256 * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *log_prior = (const float*)(wbuf + 12);
    const float *log_prob = (const float*)(wbuf + 12 + (long)C * 4);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(scores, log_prior, sizeof(float) * C);
        for (int j = 0; j < d; j++) {
            const float *lp = log_prob + ((long)j * 256);
            int v = xi[j];
            for (int c = 0; c < C; c++) {
                scores[c] += lp[(long)c * d * 256 + v];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```