```hypothesis
Family: label-nb (Naive Bayes with per-pixel categorical distributions over 0..16).
Why: Optdigits pixels have non-linear class-conditional densities (bimodal background/stroke); NB models each pixel's 17-value histogram per class, capturing this without linearity assumption. Inference is ~640 table lookups + adds (10 classes × 64 pixels), comparable to label-linear's cost.
Failure: If dev accuracy ≤ 0.9613 (label-linear) or instructions/item ≥ 5058 (label-linear).
```
```python
import json, struct, sys
import numpy as np

ALPHA = 1.0  # Laplace smoothing

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    C = card["classes"]         # 10
    V = 17                      # pixel values 0..16

    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])

    n = len(X_bytes)
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(n, d)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)

    # Count occurrences: counts[c, j, v]
    counts = np.zeros((C, d, V), dtype=np.int64)
    for i in range(n):
        c = y[i]
        x = X[i]
        for j in range(d):
            v = x[j]
            if v < V:
                counts[c, j, v] += 1

    # Add smoothing
    counts += ALPHA

    # Normalize per class per pixel to get probabilities
    sums = counts.sum(axis=2, keepdims=True)  # (C, d, 1)
    probs = counts / sums  # (C, d, V)

    # Log probabilities
    log_probs = np.log(probs).astype(np.float32)  # (C, d, V)

    # Class priors
    class_counts = np.bincount(y, minlength=C).astype(np.float64)
    class_counts += ALPHA
    priors = class_counts / class_counts.sum()
    log_priors = np.log(priors).astype(np.float32)  # (C,)

    # Write weights
    magic = 0x4E424C31  # "NBL1"
    out = struct.pack("<4i", magic, d, C, V)
    out += log_priors.tobytes()
    out += log_probs.tobytes()  # C * d * V floats, row-major

    open(sys.argv[4], "wb").write(out)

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4E424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], V = hd[3];
    if (C < 1 || C > 256 || d < 1 || V < 1 || V > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * C + 4L * C * d * V;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *log_prior = (const float *)(hd + 4);
    const float *log_prob = log_prior + C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float best_score = -INFINITY;
        unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            float score = log_prior[c];
            const float *lp = log_prob + (long)c * d * V;
            for (int j = 0; j < d; j++) {
                int v = xi[j];
                if (v >= V) v = V - 1;
                score += lp[(long)j * V + v];
            }
            if (score > best_score) {
                best_score = score;
                best_class = (unsigned char)c;
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```