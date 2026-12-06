```hypothesis
We propose "label-hashed-ngram": a linear model over hashed variable-length n-gram features (suffixes of the 16-byte context). It captures n-gram statistics discriminatively with a compact model, avoiding explicit count tables and smoothing. By directly optimizing accuracy via Adam on hashed suffixes (orders 1–5), it should exceed Kneser-Ney's 0.5157 dev accuracy while keeping inference fast (a few FNV-1a hashes and vector adds per item). If dev accuracy stays below 0.5157 or inference cost exceeds label-linear, the approach fails.
```

```python
"""Hashed n-gram linear model for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen a priori; could be tuned on last 20% of train.in)
MAX_ORDER = 5
NUM_BUCKETS = 524288  # 2^19
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 256
EPOCHS = 20

# FNV-1a 64-bit constants
FNV_OFFSET = 14695981039346656037
FNV_PRIME = 1099511628211


def fnv1a_64(arr, start, length):
    """Compute FNV-1a hash of arr[start:start+length] (bytes)."""
    h = FNV_OFFSET
    for i in range(start, start + length):
        h ^= arr[i]
        h = (h * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    class_chars = card["class_chars"]
    C = card["classes"]
    d = card["input"]["bytes"]  # 16

    # Build byte->class mapping
    mapping = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        mapping[ord(ch)] = idx

    # Load training data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Convert input bytes to class indices
    X = mapping[X_bytes]  # (n, d), values 0..C-1
    if (X == 255).any():
        raise ValueError("Unexpected byte in train.in")

    # Precompute bucket indices for each example and each order 1..MAX_ORDER
    buckets = np.zeros((n, MAX_ORDER), dtype=np.int32)
    rng = np.random.default_rng(SEED)
    for i in range(n):
        ctx = X[i]
        for L in range(1, MAX_ORDER + 1):
            # suffix of length L
            h = fnv1a_64(ctx, d - L, L)
            buckets[i, L - 1] = h % NUM_BUCKETS

    # Initialize weights and biases
    weights = rng.normal(0, 0.01, size=(NUM_BUCKETS, C)).astype(np.float32)
    biases = np.zeros(C, dtype=np.float32)

    # Adam state
    m_w = np.zeros_like(weights)
    v_w = np.zeros_like(weights)
    m_b = np.zeros_like(biases)
    v_b = np.zeros_like(biases)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            b = idx.shape[0]
            batch_buckets = buckets[idx]  # (b, MAX_ORDER)
            batch_y = y[idx]

            # Gather weights for all buckets in batch
            # shape (b, MAX_ORDER, C)
            W_batch = weights[batch_buckets]
            scores = W_batch.sum(axis=1) + biases  # (b, C)

            # Softmax
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores, dtype=np.float32)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)

            # Gradient of cross-entropy
            probs[np.arange(b), batch_y] -= 1.0
            probs /= b  # (b, C)

            # Gradient for biases
            grad_b = probs.sum(axis=0) + L2 * biases

            # Gradient for weights: each bucket gets the same probs for its example
            flat_buckets = batch_buckets.ravel()  # (b*MAX_ORDER,)
            flat_grad = np.repeat(probs, MAX_ORDER, axis=0)  # (b*MAX_ORDER, C)
            grad_w = np.zeros_like(weights)
            np.add.at(grad_w, flat_buckets, flat_grad)
            grad_w += L2 * weights

            # Adam update
            t += 1
            # weights
            m_w = beta1 * m_w + (1 - beta1) * grad_w
            v_w = beta2 * v_w + (1 - beta2) * (grad_w * grad_w)
            m_hat_w = m_w / (1 - beta1 ** t)
            v_hat_w = v_w / (1 - beta2 ** t)
            weights -= LR * m_hat_w / (np.sqrt(v_hat_w) + eps)
            # biases
            m_b = beta1 * m_b + (1 - beta1) * grad_b
            v_b = beta2 * v_b + (1 - beta2) * (grad_b * grad_b)
            m_hat_b = m_b / (1 - beta1 ** t)
            v_hat_b = v_b / (1 - beta2 ** t)
            biases -= LR * m_hat_b / (np.sqrt(v_hat_b) + eps)

    # Write weights.bin
    # Header: magic, version, C, max_order, num_buckets (all uint32 little-endian)
    magic = 0x484E4752  # "HNGR"
    version = 1
    header = struct.pack("<5I", magic, version, C, MAX_ORDER, NUM_BUCKETS)
    # mapping (256 bytes)
    map_bytes = mapping.tobytes()
    # biases (C float32 little-endian)
    bias_bytes = biases.astype("<f4").tobytes()
    # weights (NUM_BUCKETS * C float32 little-endian, row-major)
    weight_bytes = weights.astype("<f4").tobytes()

    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(map_bytes)
        f.write(bias_bytes)
        f.write(weight_bytes)


if __name__ == "__main__":
    main()
```

```c
/* Hashed n-gram linear model inference: ./infer weights.bin in.rec N
 * Each input record: 16 bytes context. Output: one byte class index. */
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

/* Read next record from a record file (4-byte LE length + data). */
static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = (uint32_t)buf[*pos] |
                 (uint32_t)buf[*pos + 1] << 8 |
                 (uint32_t)buf[*pos + 2] << 16 |
                 (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

/* FNV-1a 64-bit hash */
static uint64_t fnv1a_64(const unsigned char *data, int len) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    unsigned char *xb = N ? slurp(argv[2], &nx) : NULL;

    /* Parse header */
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x484E4752) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t version = wb[4] | wb[5]<<8 | wb[6]<<16 | wb[7]<<24;
    if (version != 1) { fprintf(stderr, "bad version\n"); return 3; }
    int C = wb[8] | wb[9]<<8 | wb[10]<<16 | wb[11]<<24;
    int max_order = wb[12] | wb[13]<<8 | wb[14]<<16 | wb[15]<<24;
    int num_buckets = wb[16] | wb[17]<<8 | wb[18]<<16 | wb[19]<<24;
    if (C < 1 || C > 256 || max_order < 1 || max_order > 16 || num_buckets <= 0) {
        fprintf(stderr, "bad header values\n"); return 3;
    }

    int header_size = 20;
    int map_size = 256;
    int bias_size = C * 4;
    int weight_size = (long)num_buckets * C * 4;
    long expected = header_size + map_size + bias_size + weight_size;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    unsigned char *mapping = wb + header_size;
    float *biases = (float *)(wb + header_size + map_size);
    float *weights = (float *)(wb + header_size + map_size + bias_size);

    /* Allocate accumulators */
    float *acc = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(xb, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        /* Convert 16 bytes to class indices */
        unsigned char ctx[16];
        for (int j = 0; j < 16; j++) {
            unsigned char idx = mapping[xi[j]];
            if (idx == 255) { fprintf(stderr, "unknown byte %d at pos %d\n", xi[j], j); return 3; }
            ctx[j] = idx;
        }

        /* Initialize scores with biases */
        for (int c = 0; c < C; c++) acc[c] = biases[c];

        /* For each suffix length 1..max_order */
        for (int L = 1; L <= max_order; L++) {
            uint64_t h = fnv1a_64(ctx + 16 - L, L);
            int bucket = h % (uint64_t)num_buckets;
            const float *w = weights + (long)bucket * C;
            for (int c = 0; c < C; c++) acc[c] += w[c];
        }

        /* Argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(acc);
    return 0;
}
```