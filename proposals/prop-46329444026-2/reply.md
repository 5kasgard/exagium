```hypothesis
Family: label-hash (feature-hashed linear model with unigram and bigram features).
Why: Captures local character interactions (bigrams) via hashing, adding expressive power over label-linear's unigrams only, while staying fast (31 hash+add per item) and small (weights scale with bucket count).
Failure: If dev accuracy ≤ 0.3375 (label-linear) or inference cost > 10k Ir/item.
```

```python
"""Feature-hashed linear model with unigram+bigram features for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x48415348, log2_B, C, reserved; float32 W[B][C], b[C] (little-endian)."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split (last 20% of train.in)
SEED = 1
BATCH = 64
MAX_EPOCHS = 10
L2 = 1e-4
LR_GRID = [0.03, 0.1, 0.3]
LOG2_B_GRID = [11, 12, 13]  # B = 2048, 4096, 8192
MULT = np.uint64(11400714819323198485)  # 2^64/phi

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def make_keys(X, d):
    """X: (N, d) uint8. Returns (N, 31) uint64 keys for unigrams+bigrams."""
    N = X.shape[0]
    keys = np.empty((N, 31), dtype=np.uint64)
    # unigrams: positions 0..15
    for i in range(d):
        keys[:, i] = (np.uint64(i) << 8) + X[:, i]  # i*256 + byte
    # bigrams: positions 0..14
    base = np.uint64(d * 256)
    for i in range(d - 1):
        keys[:, d + i] = base + (np.uint64(i) << 16) + (X[:, i].astype(np.uint64) << 8) + X[:, i + 1]
    return keys

def hash_buckets(keys, log2_B):
    """keys: (N, F) uint64 -> buckets: (N, F) uint32 in [0, 2^log2_B)."""
    return ((keys * MULT) >> (64 - log2_B)).astype(np.uint32)

def forward(buckets, W, b):
    """buckets: (N, F) uint32, W: (B, C), b: (C,) -> logits (N, C)"""
    N, F = buckets.shape
    C = W.shape[1]
    logits = np.zeros((N, C), dtype=np.float32)
    for f in range(F):
        logits += W[buckets[:, f]]
    logits += b
    return logits

def softmax_cross_entropy_grad(logits, y):
    """logits: (N, C), y: (N,) int64 -> probs (N, C), loss scalar, dlogits (N, C)"""
    N = logits.shape[0]
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    dlogits = probs
    dlogits[np.arange(N), y] -= 1.0
    dlogits /= N
    return probs, loss, dlogits

def evaluate(buckets, W, b, y):
    logits = forward(buckets, W, b)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_split(X, y, buckets, log2_B, C, lr, epochs, rng):
    B = 1 << log2_B
    W = (rng.uniform(-1, 1, (B, C)) * math.sqrt(6.0 / (31 * C))).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    N = X.shape[0]
    for _ in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            bkt = buckets[idx]
            yy = y[idx]
            logits = forward(bkt, W, b)
            _, _, dlogits = softmax_cross_entropy_grad(logits, yy)
            # gradients
            gW = np.zeros_like(W)
            for f in range(bkt.shape[1]):
                np.add.at(gW, bkt[:, f], dlogits)
            gW += L2 * W
            gb = dlogits.sum(axis=0) + L2 * b
            # Adam update
            t += 1
            mW = beta1 * mW + (1 - beta1) * gW
            vW = beta2 * vW + (1 - beta2) * (gW * gW)
            mb = beta1 * mb + (1 - beta1) * gb
            vb = beta2 * vb + (1 - beta2) * (gb * gb)
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            W -= lr * mW_hat / (np.sqrt(vW_hat) + eps)
            b -= lr * mb_hat / (np.sqrt(vb_hat) + eps)
    return W, b

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]
    # tuning split: last 20%
    split = int(0.8 * N)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    # precompute keys for all data
    keys_all = make_keys(X, d)
    keys_train = keys_all[:split]
    keys_val = keys_all[split:]
    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_W, best_b = None, None
    for log2_B in LOG2_B_GRID:
        buckets_train = hash_buckets(keys_train, log2_B)
        buckets_val = hash_buckets(keys_val, log2_B)
        for lr in LR_GRID:
            W, b = train_split(X_train, y_train, buckets_train, log2_B, C, lr, MAX_EPOCHS, rng)
            acc = evaluate(buckets_val, W, b, y_val)
            if acc > best_acc:
                best_acc = acc
                best_params = (log2_B, lr)
                best_W, best_b = W.copy(), b.copy()
    # retrain on all data with best params
    log2_B, lr = best_params
    buckets_all = hash_buckets(keys_all, log2_B)
    rng = np.random.default_rng(SEED)  # reset seed for reproducibility
    W_final, b_final = train_split(X, y, buckets_all, log2_B, C, lr, MAX_EPOCHS, rng)
    # write weights.bin
    B = 1 << log2_B
    magic = 0x48415348  # "HASH"
    header = struct.pack("<4I", magic, log2_B, C, 0)
    weight_bytes = W_final.astype("<f4").tobytes()
    bias_bytes = b_final.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + weight_bytes + bias_bytes)

if __name__ == "__main__":
    main()
```

```c
/* Feature-hashed linear model inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x48415348) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t log2_B = hd[1], C = hd[2];
    uint32_t B = 1u << log2_B;
    size_t expected = 16 + (size_t)B * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 4);
    const float *b = W + (size_t)B * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    const uint64_t MULT = 11400714819323198485ull;
    const int d = 16;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // init accumulator with bias
        for (uint32_t c = 0; c < C; c++) acc[c] = b[c];
        // unigrams
        for (int j = 0; j < d; j++) {
            uint64_t key = ((uint64_t)j << 8) + xi[j];
            uint32_t bucket = (uint32_t)((key * MULT) >> (64 - log2_B));
            const float *w = W + (size_t)bucket * C;
            for (uint32_t c = 0; c < C; c++) acc[c] += w[c];
        }
        // bigrams
        for (int j = 0; j < d - 1; j++) {
            uint64_t key = (uint64_t)d * 256 + ((uint64_t)j << 16) + ((uint64_t)xi[j] << 8) + xi[j + 1];
            uint32_t bucket = (uint32_t)((key * MULT) >> (64 - log2_B));
            const float *w = W + (size_t)bucket * C;
            for (uint32_t c = 0; c < C; c++) acc[c] += w[c];
        }
        // argmax
        unsigned char best = 0;
        for (uint32_t c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```