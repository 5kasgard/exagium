```hypothesis
Family: label-nb (Naive Bayes with per-feature 256-bin histograms).
Why: Adult has mixed ordinal/categorical features; binning makes them categorical. Naive Bayes captures non-linear feature distributions independently, complementing linear models. It's extremely fast (O(d*C) per item) and deterministic.
Failure: If accuracy <= label-linear (0.8524), feature interactions are essential and independence assumption is too strong.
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
    X_bytes = b"".join(records(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_bytes = b"".join(records(sys.argv[3]))
    y = np.frombuffer(y_bytes, dtype=np.uint8)
    d = card["input"]["bytes"]
    C = card["classes"]
    count_class = np.zeros(C, dtype=np.int64)
    count_cond = np.zeros((C, d, 256), dtype=np.int64)
    for i in range(len(y)):
        c = y[i]
        count_class[c] += 1
        for j in range(d):
            v = X[i, j]
            count_cond[c, j, v] += 1
    alpha = 1.0
    log_prior = np.log((count_class + alpha) / (len(y) + C * alpha)).astype(np.float32)
    log_cond = np.log((count_cond + alpha) / (count_class[:, None, None] + 256 * alpha)).astype(np.float32)
    magic = 0x4E424159  # 'NBAY' little-endian
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<Iii", magic, d, C))
        f.write(log_prior.tobytes())
        f.write(log_cond.tobytes())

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
    if (nw < 12 || hd[0] != 0x4E424159) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d < 1 || d > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * C + 4L * C * d * 256;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *log_prior = (const float *)(hd + 3);
    const float *log_cond = log_prior + C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = log_prior[c];
        for (int j = 0; j < d; j++) {
            const float *lc = log_cond + (long)C * d * 256; // base for class 0? Wait, layout is [C][d][256]
            // Actually log_cond is contiguous C * d * 256, with c varying slowest? We wrote log_cond.tobytes() from numpy shape (C, d, 256) row-major (C then d then 256).
            // So index = (c * d + j) * 256 + v.
            for (int c = 0; c < C; c++) {
                scores[c] += log_cond[((long)c * d + j) * 256 + xi[j]];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```