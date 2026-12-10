```hypothesis
We propose a Naive Bayes family (label-nb) that models each pixel independently per class with Laplace smoothing. This generative model captures non-linear per-pixel class-conditional distributions, which should outperform linear logistic regression on this small ordinal-pixel task. If it fails to beat label-linear (0.9613), it would indicate that the independence assumption is too restrictive for these correlated pixels.
```
```python
"""Naive Bayes for label tasks with fixed-size byte items (ordinal pixels 0..16).
python3 -s -P train.py card.json train.in train.key weights.bin
Exports: int32 magic 0x4E424C31, d, C, 0; float32 log_prior[C]; float32 log_likelihood[C][d][256]."""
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
    d, C = X.shape[1], card["classes"]
    n = X.shape[0]

    # Counts per class
    class_counts = np.bincount(y, minlength=C).astype(np.float64)
    # Counts per class, per pixel, per value (0..255)
    counts = np.zeros((C, d, 256), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        if mask.any():
            Xc = X[mask]
            for j in range(d):
                vals, cnts = np.unique(Xc[:, j], return_counts=True)
                counts[c, j, vals] = cnts

    # Laplace smoothing (add-1)
    counts += 1.0
    class_counts += 256.0  # because we added 1 for each of 256 values per pixel? Actually we add per pixel, but prior is per class.
    # Better: prior smoothing with C classes
    log_prior = np.log((class_counts - 256.0 + 1.0) / (n + C))  # class_counts originally had n_c, we added 256*d? No, we added 1 per pixel per value, not per class.
    # Let's recompute prior correctly:
    class_counts_raw = np.bincount(y, minlength=C).astype(np.float64)
    log_prior = np.log((class_counts_raw + 1.0) / (n + C))

    # Likelihood: for each class, pixel, value: (count + 1) / (class_count + 256)
    # class_count is the number of samples in that class (raw)
    log_likelihood = np.zeros((C, d, 256), dtype=np.float32)
    for c in range(C):
        denom = class_counts_raw[c] + 256.0
        for j in range(d):
            log_likelihood[c, j, :] = np.log((counts[c, j, :]) / denom)

    # Write weights
    magic = 0x4E424C31  # 'NBL1'
    out = struct.pack("<4i", magic, d, C, 0)
    out += log_prior.astype(np.float32).tobytes()
    out += log_likelihood.astype(np.float32).tobytes()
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
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d < 1) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + (long)C * 4 + (long)C * d * 256 * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *log_prior = (const float *)(hd + 4);
    const float *log_likelihood = log_prior + C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = log_prior[c];
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            for (int c = 0; c < C; c++) {
                scores[c] += log_likelihood[((long)c * d + j) * 256 + v];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```