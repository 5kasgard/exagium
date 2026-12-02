```hypothesis
We propose a hashed n-gram model (label-hngram) that maps all suffix n-grams (length 1..16) of the 16-byte context into a fixed-size weight matrix via a fast 32-bit hash. This captures variable-length context like Kneser-Ney but with a discriminative linear model trained with Adam on cross-entropy. It should beat Kneser-Ney (0.5157) because it learns optimal weights for all n-grams jointly and generalizes via hash collisions. If dev accuracy stays below 0.5157, the hash capacity or training regimen is insufficient.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
NUM_BUCKETS = 131072        # 2^17
SEED = 0x9E3779B9           # hash seed
EPOCHS = 15
BATCH_SIZE = 256
LR = 0.05
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
L2 = 1e-5
RNG_SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def hash_ngram(bytes_arr, length, seed, num_buckets):
    h = seed
    for b in bytes_arr[:length]:
        h = (h * 31 + b) & 0xFFFFFFFF
    return h % num_buckets

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    N = len(X_bytes)
    assert all(len(x) == d for x in X_bytes)
    assert all(len(y) == 1 for y in y_bytes)

    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(N, d)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)

    # Precompute bucket indices for all suffixes (length 1..16)
    buckets = np.zeros((N, d), dtype=np.uint32)
    for i in range(N):
        x = X[i]
        for L in range(1, d + 1):
            h = SEED
            for b in x[d - L:]:
                h = (h * 31 + b) & 0xFFFFFFFF
            buckets[i, L - 1] = h % NUM_BUCKETS

    rng = np.random.default_rng(RNG_SEED)
    W = (rng.normal(0, 0.01, (NUM_BUCKETS, C))).astype(np.float32)
    bias = np.zeros(C, dtype=np.float32)

    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mbias = np.zeros_like(bias); vbias = np.zeros_like(bias)
    t = 0

    for _ in range(EPOCHS):
        perm = rng.permutation(N)
        for s in range(0, N, BATCH_SIZE):
            idx = perm[s:s + BATCH_SIZE]
            B = len(idx)

            # Forward: scores = bias + sum_{j} W[buckets[idx, j]]
            scores = bias + np.sum(W[buckets[idx].reshape(-1)].reshape(B, d, C), axis=1)

            # Softmax
            max_scores = scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores - max_scores, dtype=np.float32)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)

            # Gradient
            grad = probs
            grad[np.arange(B), y[idx]] -= 1.0
            grad /= B

            # Gradient for W: accumulate over n-grams
            grad_W = np.zeros_like(W)
            batch_buckets = buckets[idx].reshape(-1)          # (B*d,)
            batch_grad = np.repeat(grad, d, axis=0)           # (B*d, C)
            np.add.at(grad_W, batch_buckets, batch_grad)
            grad_W += L2 * W

            grad_bias = grad.sum(axis=0)

            # Adam update
            t += 1
            mW = BETA1 * mW + (1 - BETA1) * grad_W
            vW = BETA2 * vW + (1 - BETA2) * (grad_W * grad_W)
            mW_hat = mW / (1 - BETA1 ** t)
            vW_hat = vW / (1 - BETA2 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + EPS)

            mbias = BETA1 * mbias + (1 - BETA1) * grad_bias
            vbias = BETA2 * vbias + (1 - BETA2) * (grad_bias * grad_bias)
            mbias_hat = mbias / (1 - BETA1 ** t)
            vbias_hat = vbias / (1 - BETA2 ** t)
            bias -= LR * mbias_hat / (np.sqrt(vbias_hat) + EPS)

    # Write weights.bin
    magic = 0x484E474D  # 'HNGM'
    version = 1
    header = struct.pack("<IIIIIII", magic, version, NUM_BUCKETS, C, d, d, SEED)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(bias.astype("<f4").tobytes())
        f.write(W.astype("<f4").tobytes())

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

static inline uint32_t hash_ngram(const unsigned char *bytes, int len, uint32_t seed, uint32_t num_buckets) {
    uint32_t h = seed;
    for (int i = 0; i < len; i++) {
        h = h * 31 + bytes[i];
    }
    return h % num_buckets;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 28) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x484E474D || hdr[1] != 1) { fprintf(stderr, "bad weights: magic/version\n"); return 3; }
    uint32_t num_buckets = hdr[2];
    uint32_t C = hdr[3];
    uint32_t d = hdr[4];
    uint32_t max_ngram = hdr[5];
    uint32_t seed = hdr[6];
    if (C < 1 || C > 256 || d != 16 || max_ngram != 16) { fprintf(stderr, "bad weights: dims\n"); return 3; }
    long expected = 28L + 4L * C + 4L * (long)num_buckets * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    float *bias = (float *)(wb + 28);
    float *W = (float *)(wb + 28 + 4L * C);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }

        memcpy(scores, bias, sizeof(float) * C);
        for (int L = 1; L <= (int)d; L++) {
            uint32_t bucket = hash_ngram(xi + d - L, L, seed, num_buckets);
            const float *wrow = W + (long)bucket * C;
            for (uint32_t c = 0; c < C; c++) scores[c] += wrow[c];
        }

        unsigned char best = 0;
        for (uint32_t c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```