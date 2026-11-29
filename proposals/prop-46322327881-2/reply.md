```hypothesis
Family: label-hash (feature-hashed n-grams + linear multinomial logistic regression).
Why: Character-level prediction benefits from n-gram context (local interactions). Label-linear uses only single-position one-hots, missing n-gram patterns. Hashing n-grams (lengths 1–4) into a fixed-size weight table captures these interactions with a small memory footprint (e.g., 2^16 buckets × 65 classes ≈ 16 MB). Tuning hash size and max n-gram length on the 20% validation split should yield a model that surpasses label-linear’s 0.3375 accuracy at comparable or lower inference cost (only ~64 hash lookups and vector adds per item).
Failure signal: If dev accuracy ≤ 0.3375, n-gram interactions via hashing are insufficient or collisions dominate; we would need a more expressive model (e.g., embeddings or trees).
```

```python
"""label-hash: feature-hashed n-grams (lengths 1–4) with linear multinomial logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x48415348, d, C, hash_bits, ngram_max; float32 W[hash_size][C], b[C]."""
import json, math, struct, sys

import numpy as np

# Tuning grid (chosen on the last 20% of train.in)
HASH_BITS_CANDIDATES = [14, 15, 16]
NGRAM_MAX_CANDIDATES = [2, 3, 4]
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def hash_ngram(pos, ngram, hash_size):
    h = 0x9e3779b97f4a7c15
    h ^= pos + 0x9e3779b9 + (h << 6) + (h >> 2)
    h &= 0xFFFFFFFFFFFFFFFF
    for b in ngram:
        h ^= b + 0x9e3779b9 + (h << 6) + (h >> 2)
        h &= 0xFFFFFFFFFFFFFFFF
    return h % hash_size

def get_ngram_hashes(context, ngram_max, hash_size):
    hashes = []
    for i in range(16):
        for L in range(1, ngram_max + 1):
            if i + L <= 16:
                hashes.append(hash_ngram(i, context[i:i+L], hash_size))
    return hashes

def compute_logits(hashes_list, W, b):
    batch = len(hashes_list)
    C = b.shape[0]
    logits = np.tile(b, (batch, 1))
    for i, hashes in enumerate(hashes_list):
        for h in hashes:
            logits[i] += W[h]
    return logits

def softmax_cross_entropy_grad(logits, y):
    batch = logits.shape[0]
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(batch), y] -= 1.0
    return probs / batch

def evaluate(X, y, W, b, ngram_max, hash_size):
    hashes_list = [get_ngram_hashes(x, ngram_max, hash_size) for x in X]
    logits = compute_logits(hashes_list, W, b)
    return (logits.argmax(axis=1) == y).mean()

def train_one_config(train_X, train_y, valid_X, valid_y, hash_bits, ngram_max, epochs):
    hash_size = 1 << hash_bits
    C = 65
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (hash_size, C)) * math.sqrt(6.0 / hash_size)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    n = len(train_X)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            batch_X, batch_y = train_X[idx], train_y[idx]
            hashes_list = [get_ngram_hashes(x, ngram_max, hash_size) for x in batch_X]
            logits = compute_logits(hashes_list, W, b)
            grad_logits = softmax_cross_entropy_grad(logits, batch_y)
            grad_b = grad_logits.sum(axis=0)
            grad_W = np.zeros_like(W)
            for i, hashes in enumerate(hashes_list):
                g = grad_logits[i]
                for h in hashes:
                    grad_W[h] += g
            grad_W += L2 * W
            grad_b += L2 * b
            t += 1
            for param, grad, m, v in [(W, grad_W, mW, vW), (b, grad_b, mb, vb)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return evaluate(valid_X, valid_y, W, b, ngram_max, hash_size), W, b

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(X)
    split = int(0.8 * n)
    train_X, train_y = X[:split], y[:split]
    valid_X, valid_y = X[split:], y[split:]

    best_acc, best_config, best_W, best_b = -1, None, None, None
    for hb in HASH_BITS_CANDIDATES:
        for nm in NGRAM_MAX_CANDIDATES:
            print(f"Tuning: hash_bits={hb}, ngram_max={nm}", file=sys.stderr)
            acc, W, b = train_one_config(train_X, train_y, valid_X, valid_y, hb, nm, epochs=10)
            print(f"  valid acc={acc:.4f}", file=sys.stderr)
            if acc > best_acc:
                best_acc, best_config = acc, (hb, nm)
                best_W, best_b = W, b

    print(f"Best: hash_bits={best_config[0]}, ngram_max={best_config[1]}, acc={best_acc:.4f}", file=sys.stderr)
    hb, nm = best_config
    hash_size = 1 << hb
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (hash_size, C)) * math.sqrt(6.0 / hash_size)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    full_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(full_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            batch_X, batch_y = X[idx], y[idx]
            hashes_list = [get_ngram_hashes(x, nm, hash_size) for x in batch_X]
            logits = compute_logits(hashes_list, W, b)
            grad_logits = softmax_cross_entropy_grad(logits, batch_y)
            grad_b = grad_logits.sum(axis=0)
            grad_W = np.zeros_like(W)
            for i, hashes in enumerate(hashes_list):
                g = grad_logits[i]
                for h in hashes:
                    grad_W[h] += g
            grad_W += L2 * W
            grad_b += L2 * b
            t += 1
            for param, grad, m, v in [(W, grad_W, mW, vW), (b, grad_b, mb, vb)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x48415348
    header = struct.pack("<5i", magic, X.shape[1], C, hb, nm)
    out = header + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-hash inference: ./infer weights.bin in.rec N
 * Each input record = 16 bytes. Output = 1 byte (class index).
 * Weights: magic 0x48415348, d, C, hash_bits, ngram_max; float32 W[hash_size][C], b[C]. */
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

static inline uint32_t hash_ngram(int pos, const unsigned char *ngram, int len, uint32_t hash_mask) {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    h ^= (uint64_t)pos + 0x9e3779b9ULL + (h << 6) + (h >> 2);
    for (int i = 0; i < len; i++) {
        h ^= (uint64_t)ngram[i] + 0x9e3779b9ULL + (h << 6) + (h >>