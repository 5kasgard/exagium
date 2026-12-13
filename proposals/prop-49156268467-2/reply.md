```hypothesis
Family: label-nb (Naive Bayes with 256-bin histograms per feature per class).
Why: Adult's 14 features are all 8-bit (ordinal quantile-binned or categorical), so a full histogram P(x_j|y) is tiny (14*2*256 floats). NB captures non-linear per-feature effects that linear models miss, trains in one deterministic counting pass, and infers in ~30 ops/item (2 classes × 14 features). It complements label-linear (oracle gap 0.08) and should beat 0.8524.
Failure: If features are strongly correlated given class, NB's independence assumption hurts calibration and accuracy.
```
```python
import json, struct, sys
import numpy as np

ALPHA = 1.0
MAGIC = 0x4E424159  # "NBAY"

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

    class_counts = np.bincount(y, minlength=C).astype(np.float64)
    log_prior = np.log(class_counts / n).astype(np.float32)

    counts = np.zeros((d, 256, C), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        if np.any(mask):
            for j in range(d):
                counts[j, :, c] = np.bincount(X[mask, j], minlength=256)

    denom = class_counts + ALPHA * 256
    log_prob = np.log((counts + ALPHA) / denom.reshape(1, 1, C)).astype(np.float32)

    out = struct.pack("<3i", MAGIC, d, C)
    out += log_prior.tobytes()
    out += log_prob.transpose(0, 2, 1).reshape(-1).tobytes()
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x4E424159) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    int C = wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24;
    if (C != 2 || d != 14) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + 4L * C + 4L * d * C * 256;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *log_prior = (const float *)(wb + 12);
    const float *log_prob = (const float *)(wb + 12 + 4 * C);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float score[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        score[0] = log_prior[0]; score[1] = log_prior[1];
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *lp = log_prob + ((long)j * C + 0) * 256 + v;
            score[0] += lp[0];
            score[1] += lp[256];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```