```hypothesis
Family: label-nb (Naive Bayes with Laplace smoothing). The Adult dataset consists of 14 features each quantized to 256 bins (255 bins + unseen). Naive Bayes is a classic strong baseline for such tabular data, often matching logistic regression accuracy while being much faster at inference (only table lookups and additions). Deterministic training requires only counting, so it fits the single-threaded, no-randomness constraint. If dev accuracy falls below label-linear (0.8524) or inference cost exceeds label-linear, the hypothesis fails.
```

```python
"""Naive Bayes for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic: no randomness, single thread.
Encoding: each feature value (0-255) used directly as index.
Exported as per-class log-prior and per-class per-feature log-conditional probabilities.
Format: int32 magic 0x4E424C31, C, d, V; float32 log_prior[C]; float32 log_cond[C][d][V]."""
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
    C = card["classes"]
    d = card["input"]["bytes"]
    V = 256  # 0-255 inclusive

    # Laplace smoothing: start counts at 1
    counts = np.ones((C, d, V), dtype=np.int64)
    class_counts = np.ones(C, dtype=np.int64)

    for xi, yi in zip(X, y):
        class_counts[yi] += 1
        for j, v in enumerate(xi):
            counts[yi, j, v] += 1

    # log priors
    log_prior = np.log(class_counts / class_counts.sum()).astype(np.float32)

    # log conditionals
    totals = counts.sum(axis=2, keepdims=True)  # (C, d, 1)
    log_cond = np.log(counts / totals).astype(np.float32)  # (C, d, V)

    # pack weights
    magic = 0x4E424C31  # 'NBL1'
    header = struct.pack("<4i", magic, C, d, V)
    out = header + log_prior.tobytes() + log_cond.tobytes()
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
    if (nw < 16 || hd[0] != 0x4E424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int C = hd[1], d = hd[2], V = hd[3];
    if (C < 1 || C > 256 || d < 1 || d > 256 || V != 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + (long)C * 4 + (long)C * d * V * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *log_prior = (const float *)(hd + 4);
    const float *log_cond = (const float *)(log_prior + C);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) score[c] = log_prior[c];
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            for (int c = 0; c < C; c++) {
                score[c] += log_cond[((long)c * d + j) * V + v];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```