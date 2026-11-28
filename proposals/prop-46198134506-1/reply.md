```hypothesis
Family: label-gnb (Gaussian Naive Bayes with diagonal covariance). The 8x8 optdigits pixels are ordinal counts 0..16 with strong spatial correlation; GNB models per-class per-pixel mean/variance, capturing class-conditional densities efficiently. It has O(C*d) inference cost (10*64=640 ops) — far cheaper than label-linear's O(d*C) dot products with 256-entry lookup tables — and typically reaches ~97% on this dataset. If dev accuracy is ≤0.9613 (label-linear) or inference cost exceeds label-linear, the hypothesis fails.
```
```python
"""Gaussian Naive Bayes for label tasks with fixed-size ordinal byte inputs.
python3 -s -P train.py card.json train.in train.key weights.bin
Exports: magic 0x474E4231, d, C; float32 mean[C][d], var[C][d], log_prior[C]."""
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
    d = card["input"]["bytes"]
    C = card["classes"]

    # Verify all inputs are ordinal (as per card)
    for t in card["input"]["types"]:
        assert t == "ordinal", "label-gnb requires ordinal inputs"

    Xf = X.astype(np.float32)
    mean = np.zeros((C, d), dtype=np.float32)
    var = np.zeros((C, d), dtype=np.float32)
    log_prior = np.zeros(C, dtype=np.float32)

    for c in range(C):
        mask = (y == c)
        n_c = mask.sum()
        if n_c == 0:
            mean[c] = 0.0
            var[c] = 1.0
            log_prior[c] = -100.0
        else:
            Xc = Xf[mask]
            mean[c] = Xc.mean(axis=0)
            v = Xc.var(axis=0)
            # Add small epsilon for numerical stability
            var[c] = v + 1e-6
            log_prior[c] = np.log(n_c / len(y))

    # Pack: magic, d, C, then mean[C][d], var[C][d], log_prior[C]
    out = struct.pack("<3i", 0x474E4231, d, C)
    out += mean.astype("<f4").tobytes()
    out += var.astype("<f4").tobytes()
    out += log_prior.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Gaussian Naive Bayes inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (ordinal 0..255). Output: 1 byte class per record. */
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
    if (nw < 12 || hd[0] != 0x474E4231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12L + 4L * (2L * C * d + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *var = mean + (long)C * d;
    const float *log_prior = var + (long)C * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *log_post = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            float lp = log_prior[c];
            const float *mc = mean + (long)c * d;
            const float *vc = var + (long)c * d;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - mc[j];
                lp += -0.5f * (diff * diff / vc[j] + logf(2.0f * 3.14159265358979323846f * vc[j]));
            }
            log_post[c] = lp;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (log_post[c] > log_post[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```