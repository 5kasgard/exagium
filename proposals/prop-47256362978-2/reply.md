```hypothesis
Family: label-nb (Naive Bayes on per-feature multinomials with Laplace smoothing).
Why: The Adult features are already discretized (ordinal → 255 quantile bins, categorical → indices with 255=unseen). A multinomial Naive Bayes with add-1 smoothing exploits this directly, needs no hyperparameters, trains in one pass, and at inference requires only 14 table lookups and 28 additions per record – comparable to label-linear but with a stronger generative prior that often wins on tabular data with binned features.
Failure signal: If dev accuracy ≤ 0.852 (label-linear) then the conditional-independence assumption hurts more than the smoothing helps.
```
```python
"""label-nb: Multinomial Naive Bayes with Laplace smoothing for tabular byte features.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Weights format (little-endian):
  uint32 magic = 0x4E424159 ('NBAY')
  uint32 d                     # input bytes (14)
  uint32 C                     # classes (2)
  float32 class_log_prior[C]   # log P(y)
  float32 feat_log_prob[d][256][C]  # log P(x_j=v | y)
Deterministic, single-threaded, stdlib + numpy only."""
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
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Count class frequencies
    class_counts = np.bincount(y, minlength=C).astype(np.float64)
    # Count feature values per class: shape (d, 256, C)
    feat_counts = np.zeros((d, 256, C), dtype=np.float64)
    for j in range(d):
        # Use advanced indexing to accumulate counts per class
        for c in range(C):
            mask = (y == c)
            if mask.any():
                vals = X[mask, j]
                np.add.at(feat_counts[j, :, c], vals, 1)

    # Laplace smoothing (add-1)
    alpha = 1.0
    class_log_prior = np.log((class_counts + alpha) / (n + C * alpha))
    # Per feature: P(x_j=v | y=c) = (count(v,c) + alpha) / (count(c) + 256*alpha)
    feat_log_prob = np.zeros((d, 256, C), dtype=np.float32)
    for j in range(d):
        for c in range(C):
            denom = class_counts[c] + 256 * alpha
            feat_log_prob[j, :, c] = np.log((feat_counts[j, :, c] + alpha) / denom)

    # Pack weights
    magic = 0x4E424159  # 'NBAY'
    out = struct.pack("<3I", magic, d, C)
    out += class_log_prior.astype("<f4").tobytes()
    out += feat_log_prob.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-nb inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte class index (0 or 1). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *path, long *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(3); }
    fseek(f, 0, SEEK_END); *len = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(*len ? *len : 1);
    if (fread(buf, 1, *len, f) != (size_t)*len) { fprintf(stderr, "short read %s\n", path); exit(3); }
    fclose(f);
    return buf;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *rec = buf + *pos + 4;
    *pos += 4 + k;
    return rec;
}

static void put_rec(FILE *f, const unsigned char *rec, uint32_t k) {
    unsigned char hdr[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(hdr, 1, 4, f); fwrite(rec, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x4E424159) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 14 || C != 2) { fprintf(stderr, "unexpected d=%d C=%d\n", d, C); return 3; }
    size_t expected = 12 + 4*C + 4*(size_t)d*256*C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *class_log_prior = (const float *)(hd + 3);
    const float *feat_log_prob = class_log_prior + C;  // [d][256][C]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score[2] = {class_log_prior[0], class_log_prior[1]};
        for (int j = 0; j < d; j++) {
            const float *tbl = feat_log_prob + (size_t)j * 256 * C + xi[j] * C;
            score[0] += tbl[0];
            score[1] += tbl[1];
        }
        out_byte = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```