```hypothesis
Family: label-hashed-ngram. A discriminative n-gram model using feature hashing (Vowpal Wabbit style) with logistic regression trained by Adam. It captures variable-order n-gram interactions (up to order 4) without storing explicit counts, generalizing better than Kneser-Ney on small data. If dev accuracy ≤ 0.5157, the hashing collisions or insufficient capacity are the cause.
```

```python
"""label-hashed-ngram: discriminative n-gram model with feature hashing.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Hashes all n-grams (orders 1..4) of the 16-byte context into a fixed table,
trains a linear classifier on top with Adam + L2."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on the tuning split: last 20% of train.in)
SEED = 1
MAX_NGRAM_ORDER = 4
HASH_BITS = 18                     # 2^18 = 262144 buckets
HASH_SIZE = 1 << HASH_BITS
LR = 0.05
L2 = 1e-5
EPOCHS = 10
BATCH_SIZE = 128
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
MAGIC = 0x48534E47                 # "GNSH" little-endian

rng = np.random.default_rng(SEED)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def hash_ngram(arr, start, length):
    """MurmurHash3-like 32-bit hash, returns bucket index."""
    h = np.uint32(0)
    for idx in range(start, start + length):
        h = h * np.uint32(1315423911) + np.uint32(arr[idx])
    h ^= h >> 16
    h *= np.uint32(0x45d9f3b)
    h ^= h >> 16
    h *= np.uint32(0x45d9f3b)
    h ^= h >> 16
    return int(h & (HASH_SIZE - 1))

def get_indices(context):
    """Return list of hash buckets for all n-grams in context."""
    inds = []
    for order in range(1, MAX_NGRAM_ORDER + 1):
        for s in range(0, 17 - order):      # 16 bytes -> 17-order positions
            inds.append(hash_ngram(context, s, order))
    return inds

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]               # 16
    C = card["classes"]                      # 65
    assert d == 16

    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Model parameters
    W = rng.normal(0, 0.01, size=(HASH_SIZE, C)).astype(np.float32)
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    t = 0

    # Precompute hash indices for all training examples (once)
    all_indices = [get_indices(X[i]) for i in range(n)]

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for batch_start in range(0, n, BATCH_SIZE):
            batch_idx = order[batch_start:batch_start + BATCH_SIZE]
            batch_size = len(batch_idx)

            # Forward: accumulate scores
            scores = np.zeros((batch_size, C), dtype=np.float32)
            for b, idx in enumerate(batch_idx):
                inds = all_indices[idx]
                if inds:
                    scores[b] += W[inds].sum(axis=0)

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            dscores = probs
            dscores[np.arange(batch_size), y[batch_idx]] -= 1.0
            dscores /= batch_size

            # Accumulate gradients per unique hash bucket
            flat_inds = []
            flat_grads = []
            for b, idx in enumerate(batch_idx):
                inds = all_indices[idx]
                if inds:
                    flat_inds.extend(inds)
                    flat_grads.extend([dscores[b]] * len(inds))
            if not flat_inds:
                continue
            flat_inds = np.array(flat_inds, dtype=np.int32)
            flat_grads = np.array(flat_grads, dtype=np.float32)   # (total_ngrams, C)

            # Sum gradients for each unique bucket
            uniq_inds, inv = np.unique(flat_inds, return_inverse=True)
            grad_sum = np.zeros((len(uniq_inds), C), dtype=np.float32)
            np.add.at(grad_sum, inv, flat_grads)

            # Add L2 regularization
            grad_sum += L2 * W[uniq_inds]

            # Adam update
            t += 1
            m_uniq = m[uniq_inds]
            v_uniq = v[uniq_inds]
            m_uniq *= BETA1
            m_uniq += (1 - BETA1) * grad_sum
            v_uniq *= BETA2
            v_uniq += (1 - BETA2) * grad_sum * grad_sum
            m_hat = m_uniq / (1 - BETA1 ** t)
            v_hat = v_uniq / (1 - BETA2 ** t)
            W[uniq_inds] -= LR * m_hat / (np.sqrt(v_hat) + EPS)
            m[uniq_inds] = m_uniq
            v[uniq_inds] = v_uniq

    # Write weights.bin
    # Header: magic, hash_size, max_ngram_order, C
    header = struct.pack("<4i", MAGIC, HASH_SIZE, MAX_NGRAM_ORDER, C)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(W.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```

```c
/* label-hashed-ngram inference: ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte (class index 0..64). */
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

static uint32_t hash_ngram(const unsigned char *ngram, int len) {
    uint32_t h = 0;
    for (int i = 0; i < len; i++) {
        h = h * 1315423911u + ngram[i];
    }
    h ^= h >> 16;
    h *= 0x45d9f3bu;
    h ^= h >> 16;
    h *= 0x45d9f3bu;
    h ^= h >> 16;
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x48534E47) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hash_size = hd[1];
    int32_t max_order = hd[2];
    int32_t C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad class count\n"); return 3; }
    long expected = 16 + 4L * (long)hash_size * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    unsigned char out_buf[1];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        for (int c = 0; c < C; c++) scores[c] = 0.0f;

        for (int order = 1; order <= max_order; order++) {
            for (int start = 0; start <= 16 - order; start++) {
                uint32_t h = hash_ngram(xi + start, order);
                uint32_t idx = h & (hash_size - 1);
                const float *row = W + (long)idx * C;
                for (int c = 0; c < C; c++) scores[c] += row[c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        out_buf[0] = best;
        put_rec(stdout, out_buf, 1);
    }
    return 0;
}
```