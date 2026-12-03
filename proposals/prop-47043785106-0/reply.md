```hypothesis
Family: label-nb (Categorical Naive Bayes with Laplace smoothing).
Why: Optdigits features are small integers (0..16) making categorical NB a natural fit; it's extremely fast at inference (O(d*C)) and requires no iterative training, so deterministic and trivial to reproduce. It often matches linear models on this dataset.
Failure: If dev accuracy is below label-linear (0.9613), the independence assumption is too lossy for these pixels.
```

```python
"""Categorical Naive Bayes for ordinal byte features (0..16).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic, single-threaded, stdlib+numpy only.
Weights format: magic(0x4E414259), d, C, K, log_prior[C], log_likelihood[C][d][K] (float32 LE)."""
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    # All features are ordinal 0..16 per task description
    K = 17
    # Counts with Laplace smoothing (add-1)
    counts = np.ones((C, d, K), dtype=np.int64)
    for i in range(n):
        c = y[i]
        counts[c, np.arange(d), X[i]] += 1
    # Log likelihoods: normalize per class per feature
    log_lik = np.log(counts / counts.sum(axis=2, keepdims=True)).astype(np.float32)
    # Log priors
    prior_counts = np.bincount(y, minlength=C) + 1
    log_prior = np.log(prior_counts / prior_counts.sum()).astype(np.float32)
    # Write weights
    magic = 0x4E414259  # "YABN" in little-endian
    header = struct.pack("<4i", magic, d, C, K)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(log_prior.tobytes())
        f.write(log_lik.tobytes())

if __name__ == "__main__":
    main()
```

```c
/* Categorical Naive Bayes inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixel counts 0..16). Output record: one byte class index. */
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
    if (nw < 16 || hd[0] != 0x4E414259) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16L + 4L * C + 4L * C * d * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *log_prior = (const float *)(hd + 4);
    const float *log_lik = log_prior + C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = log_prior[c];
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            if (v >= K) v = K - 1; // clamp just in case
            for (int c = 0; c < C; c++) {
                scores[c] += log_lik[(c * d + j) * K + v];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```