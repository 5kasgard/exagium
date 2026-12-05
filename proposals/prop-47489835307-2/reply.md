```hypothesis
Naive Bayes (label-nb) with per-feature categorical likelihoods (256 bins each) and Laplace smoothing.
Adult's quantile-binned ordinals and categoricals are naturally discrete; NB's conditional independence
assumption often works well here. It should match label-linear accuracy (~0.852) with far lower
inference cost (<200 Ir/item) since it only needs 14 table lookups + adds per record. If dev accuracy
falls below 0.845 or Ir/item exceeds 300, the hypothesis fails.
```
```python
"""Naive Bayes for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Each feature (0-255) gets a categorical distribution per class with Laplace smoothing.
Exported: int32 magic 0x4E424159, d, C; float32 log_prior[C]; float32 log_lik[d][256][C]."""
import json, struct, sys
import numpy as np

ALPHA = 1.0  # Laplace smoothing
SEED = 1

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
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    # Class counts and priors
    class_counts = np.bincount(y, minlength=C).astype(np.float64)
    log_prior = np.log(class_counts / n).astype(np.float32)

    # Feature value counts per class: [d, 256, C]
    counts = np.zeros((d, 256, C), dtype=np.float64)
    for j in range(d):
        # Use bincount per class for speed
        for c in range(C):
            mask = (y == c)
            if mask.any():
                vals = X[mask, j]
                counts[j, :, c] = np.bincount(vals, minlength=256)

    # Laplace smoothing and log likelihood
    # P(x_j=v | y=c) = (counts[j,v,c] + ALPHA) / (class_counts[c] + 256*ALPHA)
    denom = class_counts + 256.0 * ALPHA  # [C]
    log_lik = np.log((counts + ALPHA) / denom[None, None, :]).astype(np.float32)  # [d, 256, C]

    # Pack weights: magic, d, C, log_prior[C], log_lik[d][256][C]
    magic = 0x4E424159  # 'Y' 'A' 'B' 'N' little-endian = "NABY"
    header = struct.pack("<3i", magic, d, C)
    out = header + log_prior.tobytes() + log_lik.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Naive Bayes for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte class (argmax log posterior). */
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
    if (C < 1 || C > 256 || d < 1 || d > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + 4L * C + 4L * d * 256 * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *log_prior = (const float *)(hd + 3);
    const float *log_lik = log_prior + C;  // [d][256][C]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = log_prior[c];
        for (int j = 0; j < d; j++) {
            const float *lik = log_lik + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += lik[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```