```hypothesis
Family: label-nb (multinomial Naive Bayes with Laplace smoothing).
Why: The 64 pixels are ordinal counts (0..16) but treated as categorical; per-class pixel histograms capture the digit shapes well and are extremely cheap to evaluate (64×10 add-lookup per item). This often beats linear models on small ordinal-image tasks.
Failure signal: If dev accuracy ≤ 0.961 (label-linear) the independence assumption is too strong for this data.
```
```python
"""Naive Bayes for ordinal byte features (multinomial with Laplace smoothing).
python3 -s -P train.py card.json train.in train.key weights.bin
Weights: magic 0x4E424159, d, C, V=256; float32 log_prior[C], log_cond[d][V][C] (row-major)."""
import json, struct, sys
import numpy as np

ALPHA = 1.0
V = 256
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
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # counts
    prior_counts = np.bincount(y, minlength=C).astype(np.float64)
    cond_counts = np.zeros((d, V, C), dtype=np.float64)
    for j in range(d):
        # use advanced indexing to accumulate
        np.add.at(cond_counts[j], (X[:, j], y), 1.0)

    # Laplace smoothing
    cond_counts += ALPHA
    cond_probs = cond_counts / cond_counts.sum(axis=1, keepdims=True)
    log_cond = np.log(cond_probs, dtype=np.float32)  # (d, V, C)

    log_prior = np.log(prior_counts / n, dtype=np.float32)  # (C,)

    # write weights
    magic = 0x4E424159  # 'NBay'
    hdr = struct.pack("<4i", magic, d, C, V)
    out = hdr + log_prior.tobytes() + log_cond.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Naive Bayes inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output record: 1 byte (class 0..9). */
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
    if (nw < 16 || hd[0] != 0x4E424159) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], V = hd[3];
    if (d <= 0 || C <= 0 || V != 256 || nw != 16 + 4L * (C + (long)d * V * C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *log_prior = (const float *)(hd + 4);
    const float *log_cond = log_prior + C;  // [d][V][C]
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *score = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(score, log_prior, C * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *row = log_cond + ((long)j * V + xi[j]) * C;
            for (int c = 0; c < C; c++) score[c] += row[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```