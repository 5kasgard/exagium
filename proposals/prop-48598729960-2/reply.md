```hypothesis
Family: label-nb (Naive Bayes with Laplace smoothing on the 256-value per-column alphabet).
Why: Adult has 6 ordinal (quantile-binned) and 8 categorical columns; Naive Bayes is a classic strong baseline for tabular data, ignores feature correlations but captures strong marginal signals, and at inference requires only 14 table lookups and 28 float adds per item — far cheaper than label-linear.
Failure signal: if dev accuracy falls below 0.84 (more than 1.2 points behind label-linear), the independence assumption is too harmful for this task.
```

```python
"""label-nb: Naive Bayes for fixed-size byte items (ordinal and categorical treated as 256 categories).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), stdlib + numpy only, single thread.
Weights format: int32 magic 0x4E424159, d, C; float32 log_prior[C]; float32 log_prob[d][256][C]."""
import json, struct, sys

import numpy as np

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)  # not used, but kept for deterministic env

    # Laplace smoothing: add 1 to every count
    counts = np.ones((d, 256, C), dtype=np.int64)
    for i in range(X.shape[0]):
        xi = X[i]
        c = y[i]
        for j in range(d):
            counts[j, xi[j], c] += 1

    # log probabilities
    totals = counts.sum(axis=2, keepdims=True)  # (d,256,1)
    log_prob = np.log(counts.astype(np.float64) / totals).astype(np.float32)

    # class priors with Laplace
    class_counts = np.bincount(y, minlength=C).astype(np.float64) + 1.0
    log_prior = np.log(class_counts / class_counts.sum()).astype(np.float32)

    # write weights
    magic = 0x4E424159  # 'NBAY'
    out = struct.pack("<3i", magic, d, C)
    out += log_prior.tobytes()
    out += log_prob.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-nb inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class (argmax log posterior).
 * Weights: int32 magic(0x4E424159), d, C; float32 log_prior[C]; float32 log_prob[d][256][C]. */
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
    if (nw < 12 || hd[0] != 0x4E424159) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d != 14) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 12 + 4L * C + 4L * d * 256 * C;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *log_prior = (const float *)(hd + 3);
    const float *log_prob = log_prior + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        score[0] = log_prior[0];
        score[1] = log_prior[1];
        for (int j = 0; j < d; j++) {
            const float *lp = log_prob + ((long)j * 256 + xi[j]) * C;
            score[0] += lp[0];
            score[1] += lp[1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```