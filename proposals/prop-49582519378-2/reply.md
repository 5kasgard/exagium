```hypothesis
Family: label-nb (Naive Bayes with Laplace smoothing on 256-value features).
Why: Features are already discretized into 256 bins (ordinal as quantiles, categorical as indices). 
Naive Bayes is a strong baseline for discrete features, trains in one pass, and inference is 
extremely fast (14*2 table lookups per item). It should beat label-linear's 0.8524 because 
it models per-class feature distributions directly without assuming linear boundaries.
Failure: If dev accuracy <= 0.8524, the model does not improve on the linear baseline.
```

```python
"""Naive Bayes for tabular label tasks with 256-value features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic, single-threaded, stdlib+numpy only.
Weights format: magic 0x4E424159, int32 d, C, V; float32 log_prior[C]; float32 log_prob[C][d][V]."""
import json, struct, sys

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
    V = 256  # fixed by task

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Laplace smoothing: add 1 to every count
    counts = np.ones((C, d, V), dtype=np.int64)
    class_counts = np.ones(C, dtype=np.int64)

    for i in range(n):
        c = y[i]
        class_counts[c] += 1
        for j in range(d):
            counts[c, j, X[i, j]] += 1

    # log probabilities
    log_prior = np.log(class_counts / class_counts.sum()).astype(np.float32)
    # log_prob[c, j, v] = log( counts[c, j, v] / class_counts[c] )
    # but class_counts[c] is total count for class c (including the +1 per feature?).
    # Actually we added 1 per feature value, so total added per class per feature is V.
    # The denominator for feature j in class c is class_counts[c] + V? Wait: we added 1 to each of V bins.
    # So the sum over v of counts[c, j, v] = class_counts[c] + V.
    # We want P(x_j=v | y=c) = (count[c, j, v]) / (class_counts[c] + V).
    # But class_counts[c] already includes the +1 from the class prior? Let's be careful.
    # We initialized class_counts to 1 per class (for prior smoothing). Then for each sample we added 1.
    # So class_counts[c] = 1 + N_c.
    # For feature counts, we initialized to 1 per (c, j, v). Then for each sample we added 1 to the observed v.
    # So sum_v counts[c, j, v] = V + N_c = class_counts[c] - 1 + V? Actually N_c = class_counts[c] - 1.
    # So sum_v counts = V + class_counts[c] - 1.
    # To keep it simple and consistent, we can compute log_prob using the feature counts normalized by their sum.
    # That is the standard Laplace smoothing for multinomial.
    log_prob = np.log(counts / counts.sum(axis=2, keepdims=True)).astype(np.float32)

    # Write weights
    magic = 0x4E424159  # 'Y' 'A' 'B' 'N' little-endian
    hdr = struct.pack("<4i", magic, d, C, V)
    out = hdr + log_prior.tobytes() + log_prob.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Naive Bayes for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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
    if (nw < 16 || hd[0] != 0x4E424159) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], V = hd[3];
    if (C < 1 || C > 256 || V != 256 || d != 14) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * C + 4L * C * d * V;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *log_prior = (const float *)(hd + 4);
    const float *log_prob = log_prior + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = log_prior[c];
        for (int j = 0; j < d; j++) {
            const float *lp = log_prob + ((long)j * V);
            for (int c = 0; c < C; c++) scores[c] += lp[(long)c * d * V + xi[j]];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```