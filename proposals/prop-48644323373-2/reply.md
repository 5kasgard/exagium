```hypothesis
Family: label-nb (Naive Bayes with Laplace smoothing). All 14 features are treated as categorical with 256 bins; we estimate P(x_j|y) and P(y) on the full training set. Inference is a few additions per feature, so it should be faster than label-linear (≈700 Ir/item) while often matching or beating its accuracy on tabular data with discretized features. If dev accuracy is below 0.8524 or inference cost exceeds label-linear, the hypothesis fails.
```
```python
"""label-nb: Naive Bayes for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic, single-threaded, stdlib + numpy only.
Weights format: int32 magic=0x4E424C31, d, C, reserved; float32 log_prior[C]; float32 log_prob[d][256][C]."""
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
    d, C = X.shape[1], card["classes"]
    # Counts with Laplace smoothing (add-1)
    count_y = np.ones(C, dtype=np.int64)
    count_xy = np.ones((d, 256, C), dtype=np.int64)
    for xi, yi in zip(X, y):
        count_y[yi] += 1
        for j, v in enumerate(xi):
            count_xy[j, v, yi] += 1
    # Log probabilities
    log_prior = np.log(count_y / count_y.sum()).astype(np.float32)
    # P(x_j|y) = count_xy / count_y (per feature, per class)
    log_prob = np.log(count_xy / count_y.reshape(1, 1, C)).astype(np.float32)  # (d,256,C)
    # Write weights
    magic, reserved = 0x4E424C31, 0
    hdr = struct.pack("<4i", magic, d, C, reserved)
    with open(sys.argv[4], "wb") as f:
        f.write(hdr)
        f.write(log_prior.tobytes())
        f.write(log_prob.tobytes())

if __name__ == "__main__":
    main()
```
```c
/* label-nb inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: one byte class index (argmax log posterior). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4E424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C != 2 || d != 14) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 16 + (size_t)C*4 + (size_t)d*256*C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *log_prior = (const float *)(hd + 4);
    const float *log_prob = log_prior + C;               // [d][256][C]
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float score[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        score[0] = log_prior[0]; score[1] = log_prior[1];
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *lp = log_prob + ((size_t)j * 256 + v) * C;
            score[0] += lp[0];
            score[1] += lp[1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```