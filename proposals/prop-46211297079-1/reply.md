```hypothesis
Family: label-nb (Naive Bayes with per-pixel categorical distributions).
Why: Optdigits pixels are low-cardinality ordinals (0..16); a generative model with conditional independence is fast to train/infer and often strong on this classic dataset. It adds minimal CPU cost (lookup + add) and should surpass the linear baseline.
Failure signal: Dev accuracy ≤ 0.9613 (label-linear) would indicate the independence assumption is too restrictive.
```

```python
"""Naive Bayes for label tasks with fixed-size byte items (ordinal 0..16).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic, single-threaded, stdlib + numpy only.
Weights format: int32 magic=0x4C424E01, classes, features, values;
float32 log_prior[classes]; float32 log_prob[classes][features][values] (row-major)."""
import json, struct, sys

import numpy as np

SEED = 1
SMOOTH = 1.0  # Laplace smoothing

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = b"".join(records(sys.argv[2]))
    y_bytes = b"".join(records(sys.argv[3]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 10
    V = 17                              # pixel values 0..16

    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, d)
    y = np.frombuffer(y_bytes, dtype=np.uint8)

    # Count occurrences: shape (C, d, V)
    counts = np.zeros((C, d, V), dtype=np.int64)
    for i in range(len(y)):
        c = y[i]
        counts[c] += np.eye(V, dtype=np.int64)[X[i]]  # one-hot per feature

    # Add smoothing
    counts += SMOOTH
    # Normalize per class per feature
    totals = counts.sum(axis=2, keepdims=True)  # (C, d, 1)
    probs = counts / totals                     # (C, d, V)
    log_probs = np.log(probs, dtype=np.float32) # (C, d, V)

    # Class priors
    prior_counts = np.bincount(y, minlength=C).astype(np.float64) + SMOOTH
    prior = prior_counts / prior_counts.sum()
    log_prior = np.log(prior, dtype=np.float32)  # (C,)

    # Write weights
    magic = 0x4C424E01  # "LBN\x01" little-endian
    hdr = struct.pack("<4i", magic, C, d, V)
    with open(sys.argv[4], "wb") as f:
        f.write(hdr)
        f.write(log_prior.astype("<f4").tobytes())
        f.write(log_probs.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```

```c
/* Naive Bayes inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels 0..16). Output: one byte class (argmax log-posterior). */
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
    if (nw < 16 || hd[0] != 0x4C424E01) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int C = hd[1], d = hd[2], V = hd[3];
    if (C < 1 || C > 256 || d < 1 || V < 1) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16 + 4L * (C + (long)C * d * V);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *log_prior = (const float *)(hd + 4);
    const float *log_prob = log_prior + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = log_prior[c];
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            if (v >= V) { fprintf(stderr, "pixel value %d out of range [0,%d)\n", v, V); return 3; }
            const float *lp = log_prob + ((long)c * d + j) * V + v; // but c not defined here
            for (int c = 0; c < C; c++) {
                scores[c] += log_prob[((long)c * d + j) * V + v];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```