```hypothesis
Family: label-nb (Multinomial Naive Bayes with Laplace smoothing).
Why: The 64 pixel-count features (0–16) are conditionally independent given the digit class; Naive Bayes exploits this with a tiny model (10×64×17 log-probabilities) and ultra-fast inference (only additions and table lookups). It should match or exceed linear accuracy on this low-dimensional ordinal data while being far cheaper than label-linear.
Failure: If dev accuracy is below 0.96 (label-linear's 0.9613) or inference cost exceeds label-linear, the hypothesis is falsified.
```

```python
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
    V = 17  # pixel counts 0..16
    N = X.shape[0]

    class_counts = np.bincount(y, minlength=C).astype(np.int64)
    feat_counts = np.zeros((C, d, V), dtype=np.int64)
    for c in range(C):
        mask = (y == c)
        if mask.any():
            Xc = X[mask]
            for j in range(d):
                vals = Xc[:, j]
                bc = np.bincount(vals, minlength=V)
                feat_counts[c, j] = bc

    alpha = 1.0
    log_prior = np.log(class_counts / N).astype(np.float32)
    denom = class_counts[:, None, None] + alpha * V
    log_lik = np.log((feat_counts + alpha) / denom).astype(np.float32)

    magic = 0x4E424159  # "YABN" little-endian
    out = struct.pack("<4i", magic, d, C, V)
    out += log_prior.astype("<f4").tobytes()
    out += log_lik.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x4E424159) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], V = hd[3];
    if (C < 1 || C > 256 || d != 64 || V != 17) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + (long)C * 4 + (long)C * d * V * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *log_prior = (const float *)(hd + 4);
    const float *log_lik = (const float *)(log_prior + C);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = log_prior[c];
        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            if (val >= V) { fprintf(stderr, "value out of range\n"); return 3; }
            for (int c = 0; c < C; c++) {
                scores[c] += log_lik[((long)c * d + j) * V + val];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```