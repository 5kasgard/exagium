```hypothesis
Family: label-nb (Naive Bayes with Laplace smoothing). The 64 ordinal pixel counts (0..16) are modeled as independent categorical features per class. Training is a single pass counting frequencies; inference sums log-priors and log-likelihoods (64 table lookups per class). This matches the linear model's operation count but uses a generative approach that often excels on small-digit datasets. If dev accuracy falls below 0.95, the independence assumption is too lossy for this task.
```
```python
import json, struct, sys
import numpy as np

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    V = 256
    N = X.shape[0]
    
    class_counts = np.bincount(y, minlength=C).astype(np.int64)
    log_prior = np.log((class_counts + 1) / (N + C))
    
    counts = np.ones((d, C, V), dtype=np.int64)
    for j in range(d):
        for c in range(C):
            mask = (y == c)
            if np.any(mask):
                vals = X[mask, j]
                bc = np.bincount(vals, minlength=V)
                counts[j, c] += bc
    denom = class_counts + V
    log_likelihood = np.log(counts / denom.reshape(1, C, 1))
    
    magic = 0x4E424159
    out = struct.pack("<4i", magic, d, C, V)
    out += log_prior.astype(np.float32).tobytes()
    out += log_likelihood.astype(np.float32).tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x4E424159) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], V = hd[3];
    if (d != 64 || C != 10 || V != 256) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + 4L * C + 4L * d * C * V;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *log_prior = (float *)(hd + 4);
    float *log_likelihood = log_prior + C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = log_prior[c];
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            float *ll = log_likelihood + (j * C) * V;
            for (int c = 0; c < C; c++) {
                scores[c] += ll[c * V + v];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```