```hypothesis
Family: label-nb (Naive Bayes with per-class per-pixel histograms).
Why: Captures non-linear per-pixel class-conditional densities (0..16) that linear models miss, while sharing linear's O(C*d) inference cost (640 adds/item). Generative vs discriminative complementarity should improve over label-linear's 96.1%.
Failure mode: If pixel correlations are essential and conditional independence hurts more than non-linearity helps, accuracy stays ≤ label-linear.
```
```python
import json, struct, sys

import numpy as np

MAGIC = 0x4E424159  # "NBAY"
BINS = 17           # pixel counts 0..16 per card
ALPHA = 1.0         # Laplace smoothing


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(X_bytes)
    assert len(y_bytes) == n

    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(n, d)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    assert X.shape == (n, d)
    assert y.min() >= 0 and y.max() < C
    assert X.max() <= 16

    # Class priors
    class_counts = np.bincount(y, minlength=C).astype(np.float64)

    # Feature value counts per class: [C, d, BINS]
    feat_counts = np.zeros((C, d, BINS), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        if mask.any():
            Xc = X[mask]
            for j in range(d):
                vals, cnts = np.unique(Xc[:, j], return_counts=True)
                feat_counts[c, j, vals] = cnts

    # Laplace smoothing -> log probabilities
    log_prior = np.log((class_counts + ALPHA) / (n + C * ALPHA))
    denom = class_counts[:, None, None] + BINS * ALPHA
    log_lik = np.log((feat_counts + ALPHA) / denom)

    # Pack: magic, d, C, BINS (int32), log_prior[C] (float32), log_lik[C,d,BINS] (float32)
    hdr = struct.pack("<4i", MAGIC, d, C, BINS)
    out = hdr + log_prior.astype("<f4").tobytes() + log_lik.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 16 || hd[0] != 0x4E424159) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], BINS = hd[3];
    if (C < 1 || C > 256 || d != 64 || BINS != 17) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (C + (long)C * d * BINS);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *log_prior = (const float *)(hd + 4);
    const float *log_lik = log_prior + C;  // [C][d][BINS] row-major
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) score[c] = log_prior[c];
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            if (v >= BINS) v = BINS - 1;
            for (int c = 0; c < C; c++) {
                score[c] += log_lik[(long)c * d * BINS + (long)j * BINS + v];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```