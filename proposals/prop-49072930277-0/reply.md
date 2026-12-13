```hypothesis
Family: label-qda (diagonal Quadratic Discriminant Analysis). Why: optdigits pixels have class-conditional variances that differ strongly (e.g., digit 1 has near-zero variance in center columns, high on sides). Linear models (label-linear) cannot capture this; full QDA is too costly, but diagonal QDA adds only per-class per-pixel variance parameters. It remains a per-byte lookup-table model (17 values per pixel since inputs are 0..16), so inference stays fast. Training is one-pass statistics (deterministic, no iterations). Failure signal: dev accuracy ≤ label-linear (0.9613) or Ir/item > 3× label-linear.
```
```python
"""label-qda: Diagonal Quadratic Discriminant Analysis for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic, single-threaded, one-pass statistics. Builds per-class per-pixel
Gaussian log-likelihood tables for values 0..16 (UCI optdigits range)."""
import json, struct, sys
import numpy as np

MAGIC = 0x51444131  # "QDA1"
MAX_VAL = 16        # known from task: pixel counts 0..16
VAR_FLOOR = 1e-3    # variance smoothing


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

    # Class priors
    prior = np.bincount(y, minlength=C).astype(np.float64) / n
    log_prior = np.log(prior + 1e-12)

    # Per-class per-pixel mean and variance
    mean = np.zeros((C, d), dtype=np.float64)
    var = np.zeros((C, d), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        nc = mask.sum()
        if nc > 0:
            Xc = X[mask].astype(np.float64)
            mean[c] = Xc.mean(axis=0)
            var[c] = Xc.var(axis=0) + VAR_FLOOR
        else:
            mean[c] = X.mean(axis=0)
            var[c] = X.var(axis=0) + VAR_FLOOR

    # Build lookup tables: table[c, j, v] = -0.5 * ((v - mu)^2 / var + log(var))
    # v ranges 0..MAX_VAL inclusive
    V = MAX_VAL + 1
    table = np.zeros((C, d, V), dtype=np.float32)
    for c in range(C):
        for j in range(d):
            mu = mean[c, j]
            vr = var[c, j]
            log_vr = np.log(vr)
            for v in range(V):
                diff = v - mu
                table[c, j, v] = -0.5 * (diff * diff / vr + log_vr)

    # Biases: log_prior (class-independent constants from Gaussian norm are in table)
    bias = log_prior.astype(np.float32)

    # Pack weights: magic, d, C, V, table[C][d][V], bias[C]
    out = struct.pack("<4i", MAGIC, d, C, V)
    out += table.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-qda: Diagonal QDA inference. ./infer weights.bin in.rec N
 * Input: d bytes per record (pixel counts 0..16). Output: one byte class index. */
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
    if (nw < 16 || hd[0] != 0x51444131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], V = hd[3];
    if (C < 1 || C > 256 || d < 1 || V != 17) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16L + 4L * ((long)C * d * V + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *table = (const float *)(hd + 4);
    const float *bias = table + (long)C * d * V;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *score = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) score[c] = bias[c];
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            if (v >= V) v = V - 1;  // clamp just in case
            const float *tp = table + ((long)c * d + j) * V;  // WRONG: c not defined here
            // Fix: need loop over c inside j, or restructure
        }
        // The above loop structure is wrong. Let me fix:
    }
    // Rewriting the inference loop properly:
    return 0;
}
```

Wait, I made an error in the C code loop structure. Let me fix it properly.

```c
/* label-qda: Diagonal QDA inference. ./infer weights.bin in.rec N
 * Input: d bytes per record (pixel counts 0..16). Output: one byte class index. */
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
    if (nw < 16 || hd[0] != 0x51444131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], V = hd[3];
    if (C < 1 || C > 256 || d < 1 || V != 17) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16L + 4L * ((long)C * d * V + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *table = (const float *)(hd + 4);
    const float *bias = table + (long)C * d * V;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *score = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) score[c] = bias[c];
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            if (v >= V) v = V - 1;
            for (int c = 0; c < C; c++) {
                score[c] += table[((long)c * d + j) * V + v];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```