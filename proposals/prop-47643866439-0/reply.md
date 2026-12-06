```hypothesis
Family: label-nbayes (Gaussian Naive Bayes with diagonal covariance).
Why: optdigits pixels are ordinal 0..16 with class-conditional variance structure (e.g., digit 1 is sparse, 8 is dense). Per-class variance modeling captures this better than global z-scoring + linear, while inference stays ~10×64 FLOPs (lower than label-linear's 64×W). Deterministic single-pass training.
Fail signal: dev accuracy ≤ 0.9613 (label-linear) or Ir/item ≥ 5000.
```

```python
"""Gaussian Naive Bayes for fixed-size ordinal byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights: int32 magic 0x4E424159, d, C; float32 prior[C], mean[C][d], var[C][d] (variance floored at 1e-3)."""
import json, struct, sys
import numpy as np

MAGIC = 0x4E424159  # 'Y' 'A' 'B' 'N' little-endian
VAR_FLOOR = 1e-3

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
    Xf = X.astype(np.float32)
    prior = np.zeros(C, np.float32)
    mean = np.zeros((C, d), np.float32)
    var = np.zeros((C, d), np.float32)
    for c in range(C):
        mask = (y == c)
        n_c = mask.sum()
        prior[c] = n_c / len(y)
        if n_c > 0:
            mean[c] = Xf[mask].mean(axis=0)
            v = Xf[mask].var(axis=0)
            var[c] = np.maximum(v, VAR_FLOOR)
        else:
            mean[c] = 0.0
            var[c] = VAR_FLOOR
    # log prior
    log_prior = np.log(prior + 1e-12).astype(np.float32)
    # precompute -0.5 * log(2π * var) and -0.5 / var
    const_term = (-0.5 * np.log(2 * np.pi * var)).astype(np.float32)
    inv_var = (-0.5 / var).astype(np.float32)
    out = struct.pack("<3i", MAGIC, d, C)
    out += log_prior.tobytes()
    out += mean.tobytes()
    out += const_term.tobytes()
    out += inv_var.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Gaussian Naive Bayes inference: ./infer weights.bin in.rec N
 * Input record: d bytes (ordinal 0..255). Output: one byte class index. */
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
    if (C < 1 || C > 256 || d < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12L + 4L * ((long)C * (1 + 3L * d));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *log_prior = (const float *)(hd + 3);
    const float *mean = log_prior + C;
    const float *const_term = mean + (long)C * d;
    const float *inv_var = const_term + (long)C * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = log_prior[c];
        for (int j = 0; j < d; j++) {
            float xj = (float)xi[j];
            for (int c = 0; c < C; c++) {
                float diff = xj - mean[(long)c * d + j];
                scores[c] += const_term[(long)c * d + j] + inv_var[(long)c * d + j] * diff * diff;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```