```hypothesis
Family: label-hashngram (hashed suffix n-gram linear model). It extracts suffixes of length 1..max_order from the 16-byte context, hashes each to a fixed table, and learns a weight vector per bucket via discriminative SGD on cross-entropy. This captures sequential dependencies like Kneser-Ney but generalizes better through learned dense weights and hash-based smoothing, while staying fast (O(max_order) hashes + table lookups per item). If dev accuracy ≤ 0.5157, it shows count-based smoothing still beats discriminative hashing at this data scale.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on last 20% of train.in, then fixed for full training)
MAX_ORDER = 5
NUM_BUCKETS = 32768
BATCH = 128
LR = 0.1
EPOCHS = 10
SEED = 1
L2 = 1e-5
HASH_BASE = 131

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def hash_suffixes(context, max_order, mask, base):
    """Return list of hashes for suffixes of length 1..max_order."""
    hashes = []
    h = 0
    pow_base = 1
    for L in range(1, max_order + 1):
        idx = 16 - L
        h = (context[idx] * pow_base + h) & 0xFFFFFFFF
        hashes.append(h & mask)
        pow_base = (pow_base * base) & 0xFFFFFFFF
    return hashes

def main():
    card = json.load(open(sys.argv[1]))
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(-1, 16)
    y = np.array([r[0] for r in y_recs], dtype=np.int64)
    n = X.shape[0]
    C = card["classes"]
    assert C == 65

    mask = NUM_BUCKETS - 1
    rng = np.random.default_rng(SEED)
    W = rng.normal(0, 0.01, size=(NUM_BUCKETS, C)).astype(np.float32)

    # Adam state
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    # Precompute hashes for all training items
    all_hashes = [hash_suffixes(X[i], MAX_ORDER, mask, HASH_BASE) for i in range(n)]

    indices = np.arange(n)
    for _ in range(EPOCHS):
        rng.shuffle(indices)
        for start in range(0, n, BATCH):
            batch_idx = indices[start:start + BATCH]
            bs = len(batch_idx)
            grad_W = np.zeros_like(W)
            for idx in batch_idx:
                hashes = all_hashes[idx]
                logits = np.zeros(C, dtype=np.float32)
                for h in hashes:
                    logits += W[h]
                logits -= logits.max()
                exp_logits = np.exp(logits)
                probs = exp_logits / exp_logits.sum()
                probs[y[idx]] -= 1.0
                for h in hashes:
                    grad_W[h] += probs
            grad_W /= bs
            grad_W += L2 * W
            t += 1
            m = beta1 * m + (1 - beta1) * grad_W
            v = beta2 * v + (1 - beta2) * (grad_W * grad_W)
            m_hat = m / (1 - beta1 ** t)
            v_hat = v / (1 - beta2 ** t)
            W -= LR * m_hat / (np.sqrt(v_hat) + eps)

    magic = 0x4D474E48  # 'HNGM'
    out = struct.pack("<5I", magic, 1, MAX_ORDER, NUM_BUCKETS, C)
    out += W.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4D474E48 || hd[1] != 1) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t max_order = hd[2];
    uint32_t num_buckets = hd[3];
    uint32_t C = hd[4];
    if (C != 65 || num_buckets == 0 || (num_buckets & (num_buckets - 1)) != 0 || max_order == 0 || max_order > 16) {
        fprintf(stderr, "bad weights params\n"); return 3;
    }
    size_t expected = 20 + (size_t)num_buckets * C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 5);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = (float *)malloc(C * sizeof(float));
    uint32_t mask = num_buckets - 1;
    const uint32_t BASE = 131;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        for (uint32_t c = 0; c < C; c++) scores[c] = 0.0f;
        uint32_t h = 0;
        uint32_t pow_base = 1;
        for (uint32_t L = 1; L <= max_order; L++) {
            uint32_t idx = 16 - L;
            h = (xi[idx] * pow_base + h) & 0xFFFFFFFF;
            uint32_t bucket = h & mask;
            const float *w = W + (size_t)bucket * C;
            for (uint32_t c = 0; c < C; c++) scores[c] += w[c];
            pow_base = (pow_base * BASE) & 0xFFFFFFFF;
        }
        unsigned char best = 0;
        for (uint32_t c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```