```hypothesis
Family: label-nb (Naive Bayes with per-pixel categorical distributions). Optdigits pixels are 0–16 ordinal counts; given the digit class, pixels are approximately independent, so NB should capture the strong per-class pixel biases (e.g., digit 1 has a vertical stroke). With Laplace smoothing and log-space inference, it should exceed label-linear (0.9613) at similar CPU cost (~5k Ir/item). Failure to beat linear would imply pixel dependencies are essential and NB's independence assumption is too lossy.
```
```python
"""Naive Bayes for optdigits: per-class categorical pixel distributions (0..16) with Laplace smoothing.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights: magic 0x4E424159, d=64, C=10; float32 log_prior[C], log_lik[C][d][17] (row-major)."""
import json, struct, sys
import numpy as np

MAGIC = 0x4E424159  # 'Y' 'A' 'B' 'N' little-endian
ALPHA = 1.0  # Laplace smoothing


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
    d = card["input"]["bytes"]  # 64
    C = card["classes"]         # 10
    V = 17                      # pixel values 0..16

    # Class priors
    prior = np.bincount(y, minlength=C).astype(np.float64)
    prior = (prior + ALPHA) / (prior.sum() + ALPHA * C)
    log_prior = np.log(prior).astype(np.float32)

    # Likelihoods: log_lik[c, j, v] = log P(x_j=v | y=c)
    counts = np.zeros((C, d, V), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        if mask.any():
            Xc = X[mask]
            for j in range(d):
                # bincount on 0..16
                bc = np.bincount(Xc[:, j], minlength=V).astype(np.float64)
                counts[c, j] = bc
    counts += ALPHA
    counts /= counts.sum(axis=2, keepdims=True)
    log_lik = np.log(counts).astype(np.float32)  # (C, d, V)

    # Pack weights: magic, d, C, V; then log_prior[C], log_lik[C*d*V]
    hdr = struct.pack("<4i", MAGIC, d, C, V)
    body = log_prior.tobytes() + log_lik.tobytes()
    open(sys.argv[4], "wb").write(hdr + body)


if __name__ == "__main__":
    main()
```
```c
/* Naive Bayes inference for optdigits: ./infer weights.bin in.rec N
 * Input: 64 bytes per record (pixel counts 0..16). Output: 1 byte class (argmax log-posterior). */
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
    if (nw < 16 || hd[0] != 0x4E424159) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], V = hd[3];
    if (d != 64 || C != 10 || V != 17) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16L + 4L * (C + (long)C * d * V);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *log_prior = (const float *)(hd + 4);
    const float *log_lik = log_prior + C;  // [C][d][V]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[10];
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = log_prior[c];
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            if (v >= V) v = V - 1;  // clamp, shouldn't happen
            const float *lik = log_lik + ((long)c * d + j) * V;  // will fix c in loop
            for (int c = 0; c < C; c++) {
                scores[c] += log_lik[((long)c * d + j) * V + v];
            }
        }
        best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```