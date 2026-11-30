```hypothesis
Family: label-nb (Multinomial Naive Bayes with Laplace smoothing). The optdigits features are low-count ordinal pixels (0–16), which are well-modelled by independent categorical distributions per class. Naive Bayes is known to achieve ~98% on this dataset, beating logistic regression (label-linear) at similar inference cost (linear dot product). If dev accuracy is below 0.96, the independence assumption fails badly.
```

```python
"""Multinomial Naive Bayes for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Chooses smoothing alpha on the last 20% of train.in (tuning split), then trains on all data.
Exports weights in the Table family format (magic 0x54424C31, d, H=0, C; float32 T[d][256][C], b1[C])."""
import json, math, struct, sys

import numpy as np

ALPHAS = [0.1, 0.5, 1.0, 2.0, 5.0]
SEED = 1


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
    # read all training data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # tuning split: last 20% in file order
    val_size = n // 5
    tr_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    best_alpha = ALPHAS[0]
    best_acc = -1.0
    # try each alpha on tuning split
    for alpha in ALPHAS:
        # compute log priors and log likelihoods on training portion
        prior = np.zeros(C, dtype=np.float64)
        # counts[class, feature, value]
        counts = np.zeros((C, d, 256), dtype=np.int64)
        for i in tr_idx:
            c = y[i]
            prior[c] += 1
            for j in range(d):
                counts[c, j, X[i, j]] += 1
        prior_log = np.log((prior + alpha) / (prior.sum() + alpha * C))
        # likelihood: P(x_j=v | y=c) = (count + alpha) / (class_count + alpha*256)
        class_counts = counts.sum(axis=(1, 2))  # (C,)
        likelihood = (counts + alpha) / (class_counts[:, None, None] + alpha * 256)
        log_likelihood = np.log(likelihood).astype(np.float32)  # (C, d, 256)
        # evaluate on validation
        correct = 0
        for i in val_idx:
            scores = prior_log.copy()
            for j in range(d):
                v = X[i, j]
                scores += log_likelihood[:, j, v]
            pred = int(np.argmax(scores))
            if pred == y[i]:
                correct += 1
        acc = correct / len(val_idx)
        if acc > best_acc:
            best_acc = acc
            best_alpha = alpha

    # retrain on full data with best_alpha
    prior = np.zeros(C, dtype=np.float64)
    counts = np.zeros((C, d, 256), dtype=np.int64)
    for i in range(n):
        c = y[i]
        prior[c] += 1
        for j in range(d):
            counts[c, j, X[i, j]] += 1
    prior_log = np.log((prior + best_alpha) / (prior.sum() + best_alpha * C)).astype(np.float32)
    class_counts = counts.sum(axis=(1, 2))
    likelihood = (counts + best_alpha) / (class_counts[:, None, None] + best_alpha * 256)
    log_likelihood = np.log(likelihood).astype(np.float32)  # (C, d, 256)

    # Table family layout: T[d][256][C] (row-major j, v, c), then b1[C]
    # We need T[j, v, c] = log_likelihood[c, j, v]
    T = np.transpose(log_likelihood, (1, 2, 0))  # (d, 256, C)
    b1 = prior_log  # (C,)

    # write weights.bin
    magic = 0x54424C31
    H = 0
    out = struct.pack("<4i", magic, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Naive Bayes (linear) inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights format: int32 magic 0x54424C31, d, H=0, C; float32 T[d][256][C], b1[C]. */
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
    int d = hd[1], H = hd[2], C = hd[3];
    if (H != 0 || C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(scores, b1, sizeof(float) * C);
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += t[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```