```hypothesis
Family: label-nb (Naive Bayes with per-feature categorical distributions, Laplace smoothing).
Why: Adult features are quantized to 256 bins; Naive Bayes exploits conditional independence, is extremely fast at inference (only additions and table lookups), and often complements linear models. With 14 features and 2 classes, the model is tiny (7170 float32 weights).
Failure signal: If dev accuracy ≤ 0.8524 (label-linear's score), the independence assumption is too restrictive for this dataset.
```

```python
import json, struct, sys
import numpy as np

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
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

    # Counts: shape (C, d, 256)
    counts = np.ones((C, d, 256), dtype=np.int64)  # Laplace +1
    class_counts = np.ones(C, dtype=np.int64)       # Laplace +1 for prior
    for c in range(C):
        mask = (y == c)
        class_counts[c] += mask.sum()
        for j in range(d):
            vals = X[mask, j]
            # bincount with minlength=256
            bc = np.bincount(vals, minlength=256)
            counts[c, j] += bc

    # Log probabilities
    log_prior = np.log(class_counts / class_counts.sum()).astype(np.float32)
    # P(x_j=v | y=c) = (counts[c,j,v]) / (class_counts[c] + 256)  (since we added 1 to each of 256 bins)
    denom = (class_counts[:, None, None] + 256).astype(np.float32)
    log_prob = np.log(counts.astype(np.float32) / denom).astype(np.float32)  # (C, d, 256)

    # Pack weights: magic, d, C, log_prior[C], log_prob[C][d][256]
    magic = 0x4E414259  # 'NABY'
    header = struct.pack("<3i", magic, d, C)
    body = log_prior.tobytes() + log_prob.tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x4E414259) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C != 2 || d != 14) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 12 + 4L * (C + (long)C * d * 256);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *log_prior = (const float *)(wb + 12);
    const float *log_prob = log_prior + C;  // [C][d][256]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score0 = log_prior[0];
        float score1 = log_prior[1];
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            score0 += log_prob[(0 * d + j) * 256 + v];
            score1 += log_prob[(1 * d + j) * 256 + v];
        }
        best = (score1 > score0) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```