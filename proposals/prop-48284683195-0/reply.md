```hypothesis
Family: label-gnb (Gaussian Naive Bayes). It models each class with per-pixel mean/variance, exploiting the ordinal 0..16 pixel structure. With only ~1930 float32 params it is tiny and fast (O(C*d) per item). It should beat label-linear (0.9613) because it captures class-specific pixel distributions rather than a single shared linear boundary. Failure to beat 0.9613 would indicate the conditional-independence assumption is too strong for these correlated pixels.
```
```python
import json, math, struct, sys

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
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]
    Xf = X.astype(np.float32)

    log_prior = np.zeros(C, np.float32)
    mean = np.zeros((C, d), np.float32)
    inv_var = np.zeros((C, d), np.float32)
    const_term = np.zeros((C, d), np.float32)

    for c in range(C):
        mask = (y == c)
        n_c = mask.sum()
        log_prior[c] = math.log(n_c / n)
        Xc = Xf[mask]
        mean[c] = Xc.mean(axis=0)
        var = Xc.var(axis=0) + 1e-6
        inv_var[c] = 1.0 / var
        log_var = np.log(var)
        const_term[c] = -0.5 * (log_var + math.log(2 * math.pi))

    magic = 0x474E4231  # 'GNB1'
    header = struct.pack("<4i", magic, d, C, 0)
    out = header
    out += log_prior.astype("<f4").tobytes()
    out += mean.astype("<f4").tobytes()
    out += inv_var.astype("<f4").tobytes()
    out += const_term.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x474E4231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d != 64 || nw != 16 + 4L * (C + 3L * C * d)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *log_prior = (const float *)(hd + 4);
    const float *mean = log_prior + C;
    const float *inv_var = mean + (long)C * d;
    const float *const_term = inv_var + (long)C * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float best_score = -1e30f; unsigned char best = 0;
        for (int c = 0; c < C; c++) {
            float score = log_prior[c];
            for (int j = 0; j < d; j++) {
                int idx = c * d + j;
                float diff = (float)xi[j] - mean[idx];
                score += const_term[idx] - 0.5f * diff * diff * inv_var[idx];
            }
            if (score > best_score) { best_score = score; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```