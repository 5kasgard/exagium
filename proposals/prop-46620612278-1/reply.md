```hypothesis
Family: label-naivebayes (Gaussian Naive Bayes). The 64 pixel counts are roughly conditionally independent given the digit class, so a generative model with per-class per-pixel mean/variance should capture the signal efficiently. Training is a single pass (O(n*d)), inference is 10*64 multiply-adds, far cheaper than label-linear's 64*10 dot product. If accuracy on dev falls below label-linear's 0.9613, the independence assumption is too lossy for this data.
```

```python
"""Gaussian Naive Bayes for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic, single thread, stdlib+numpy only.
Weights format: int32 magic 0x4E424159, d, C; float32 priors[C], means[C*d], vars[C*d]."""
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # Compute statistics per class
    priors = np.zeros(C, dtype=np.float64)
    means = np.zeros((C, d), dtype=np.float64)
    vars = np.zeros((C, d), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        count = mask.sum()
        priors[c] = count / n
        if count > 0:
            Xc = X[mask].astype(np.float64)
            means[c] = Xc.mean(axis=0)
            vars[c] = Xc.var(axis=0) + 1e-9
        else:
            means[c] = 0.0
            vars[c] = 1.0
    # Convert to float32
    priors_f = priors.astype(np.float32)
    means_f = means.astype(np.float32)
    vars_f = vars.astype(np.float32)
    # Write weights.bin
    magic = 0x4E424159  # 'NABY' in little-endian bytes: Y B A N
    out = struct.pack("<3i", magic, d, C)
    out += priors_f.tobytes()
    out += means_f.tobytes()
    out += vars_f.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Gaussian Naive Bayes for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class. */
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
    if (hd[0] != 0x4E424159) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    long expected = 12 + 4L * (C + 2L * C * d);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *priors = (float *)(hd + 3);
    float *means = priors + C;
    float *vars = means + (long)C * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;
    const float LOG_2PI = 1.8378770664093453f; // log(2*pi)
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float best_score = -1e30f; int best_class = 0;
        for (int c = 0; c < C; c++) {
            float score = logf(priors[c]);
            const float *mean_c = means + (long)c * d;
            const float *var_c = vars + (long)c * d;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - mean_c[j];
                float var = var_c[j];
                score += -0.5f * LOG_2PI - 0.5f * logf(var) - 0.5f * diff * diff / var;
            }
            if (score > best_score) { best_score = score; best_class = c; }
        }
        out_byte = (unsigned char)best_class;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```