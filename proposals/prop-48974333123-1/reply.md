```hypothesis
The label-mixngram family stores next-character counts for all suffix n-grams (orders 1–16) of the 16-byte context in fixed-size hash tables (32768 buckets per order, uint16 counts). Interpolation weights for the 16 orders are learned by maximum likelihood on the tuning split (last 20% of training data) using gradient descent, then the tables are rebuilt on all training data. This replaces Kneser-Ney's hand-crafted discounts with a learned convex combination, uses the full 16-byte context without backing off, and minimizes collisions via per-order tables. If dev accuracy ≤ 0.5157, hashing collisions or insufficient capacity hurt more than learned interpolation helps.
```

```python
import json
import struct
import sys

import numpy as np

BUCKET_BITS = 15
NUM_BUCKETS = 1 << BUCKET_BITS  # 32768
NUM_ORDERS = 16
NUM_CLASSES = 65
CONTEXT_LEN = 16
HASH_BASE = 131
MAGIC = 0x4D49584E  # 'MIXN'
VERSION = 1
HEADER_FMT = "<IBBBBB"  # magic, version, bucket_bits, num_orders, num_classes, context_len
HEADER_SIZE = 9 + 16 * 4 + 7  # 80 bytes with padding


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def hash_suffix(suffix):
    """Deterministic 64-bit polynomial hash of bytes."""
    h = 0
    for b in suffix:
        h = (h * HASH_BASE + b) & 0xFFFFFFFFFFFFFFFF
    return h


def build_counts(contexts, targets, num_examples):
    """Build count tables: [order, bucket, class] uint16."""
    counts = np.zeros((NUM_ORDERS, NUM_BUCKETS, NUM_CLASSES), dtype=np.uint16)
    for i in range(num_examples):
        ctx = contexts[i]
        tgt = targets[i]
        for d in range(1, NUM_ORDERS + 1):
            suffix = ctx[CONTEXT_LEN - d:]
            h = hash_suffix(suffix)
            idx = h & (NUM_BUCKETS - 1)
            counts[d - 1, idx, tgt] += 1
    return counts


def learn_weights(counts_train, contexts_tune, targets_tune):
    """Learn interpolation weights via gradient descent on tuning set."""
    n_tune = len(contexts_tune)
    # Precompute p_d(y) for each tune example and order
    p_d_y = np.zeros((n_tune, NUM_ORDERS), dtype=np.float32)
    for i in range(n_tune):
        ctx = contexts_tune[i]
        tgt = targets_tune[i]
        for d in range(1, NUM_ORDERS + 1):
            suffix = ctx[CONTEXT_LEN - d:]
            h = hash_suffix(suffix)
            idx = h & (NUM_BUCKETS - 1)
            bucket = counts_train[d - 1, idx]
            total = bucket.sum()
            p_d_y[i, d - 1] = (bucket[tgt] + 1.0) / (total + NUM_CLASSES)

    # Gradient descent on softmax parameters
    theta = np.zeros(NUM_ORDERS, dtype=np.float32)
    lr = 0.1
    for _ in range(50):
        w = np.exp(theta - theta.max())
        w /= w.sum()
        p_mix = p_d_y @ w  # (n_tune,)
        # Gradient: sum_i w_d * (p_d_y[i,d] / p_mix[i] - 1)
        ratio = p_d_y / p_mix[:, None]  # (n_tune, 16)
        grad = (w * (ratio - 1.0)).sum(axis=0)
        theta += lr * grad
    w = np.exp(theta - theta.max())
    return w / w.sum()


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == CONTEXT_LEN
    assert card["classes"] == NUM_CLASSES

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, CONTEXT_LEN)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_total = len(X)
    n_tune = n_total // 5
    n_train = n_total - n_tune

    # Split: first 80% for count-building during weight learning, last 20% for tuning
    X_train, X_tune = X[:n_train], X[n_train:]
    y_train, y_tune = y[:n_train], y[n_train:]

    # Build counts on train split for weight learning
    counts_train = build_counts(X_train, y_train, n_train)

    # Learn interpolation weights on tune split
    weights = learn_weights(counts_train, X_tune, y_tune)

    # Build final counts on all data
    counts_all = build_counts(X, y, n_total)

    # Write weights.bin
    with open(sys.argv[4], "wb") as f:
        # Header
        hdr = struct.pack(HEADER_FMT, MAGIC, VERSION, BUCKET_BITS, NUM_ORDERS, NUM_CLASSES, CONTEXT_LEN)
        hdr += np.array(weights, dtype="<f4").tobytes()
        hdr += b"\x00" * 7  # padding to 80 bytes
        f.write(hdr)
        # Counts: order-major, little-endian uint16
        f.write(counts_all.astype("<u2").tobytes())


if __name__ == "__main__":
    main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MAGIC 0x4D49584E
#define VERSION 1
#define BUCKET_BITS 15
#define NUM_BUCKETS (1 << BUCKET_BITS)
#define NUM_ORDERS 16
#define NUM_CLASSES 65
#define CONTEXT_LEN 16
#define HASH_BASE 131
#define HEADER_SIZE 80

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

static uint32_t hash_suffix(const unsigned char *suffix, int d) {
    uint64_t h = 0;
    for (int i = 0; i < d; i++) h = h * HASH_BASE + suffix[i];
    return (uint32_t)(h & (NUM_BUCKETS - 1));
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    unsigned char *xbuf = N ? slurp(argv[2], &nx) : NULL;

    if (nw < HEADER_SIZE) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = wbuf[0] | wbuf[1] << 8 | wbuf[2] << 16 | (uint32_t)wbuf[3] << 24;
    if (magic != MAGIC) { fprintf(stderr, "bad magic\n"); return 3; }
    uint8_t version = wbuf[4];
    uint8_t bucket_bits = wbuf[5];
    uint8_t num_orders = wbuf[6];
    uint8_t num_classes = wbuf[7];
    uint8_t context_len = wbuf[8];
    if (version != VERSION || bucket_bits != BUCKET_BITS || num_orders != NUM_ORDERS ||
        num_classes != NUM_CLASSES || context_len != CONTEXT_LEN) {
        fprintf(stderr, "bad header params\n"); return 3;
    }
    float weights[NUM_ORDERS];
    memcpy(weights, wbuf + 9, NUM_ORDERS * sizeof(float));

    size_t counts_size = (size_t)NUM_ORDERS * NUM_BUCKETS * NUM_CLASSES * sizeof(uint16_t);
    if (nw != HEADER_SIZE + (long)counts_size) { fprintf(stderr, "bad weights size\n"); return 3; }
    const uint16_t *counts = (const uint16_t *)(wbuf + HEADER_SIZE);

    float mix[NUM_CLASSES];
    float p_d[NUM_CLASSES];
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(xbuf, nx, &pos, &k);
        if (k != CONTEXT_LEN) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, CONTEXT_LEN); return 3; }

        for (int c = 0; c < NUM_CLASSES; c++) mix[c] = 0.0f;

        for (int d = 1; d <= NUM_ORDERS; d++) {
            uint32_t idx = hash_suffix(xi + CONTEXT_LEN - d, d);
            const uint16_t *bucket = counts + ((d - 1) * NUM_BUCKETS + idx) * NUM_CLASSES;

            uint32_t total = 0;
            for (int c = 0; c < NUM_CLASSES; c++) total += bucket[c];
            float denom = 1.0f / (total + NUM_CLASSES);
            for (int c = 0; c < NUM_CLASSES; c++) {
                p_d[c] = (bucket[c] + 1) * denom;
                mix[c] += weights[d - 1] * p_d[c];
            }
        }

        best = 0;
        for (int c = 1; c < NUM_CLASSES; c++) if (mix[c] > mix[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```