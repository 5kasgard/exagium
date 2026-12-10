```hypothesis
Family: label-hashngram (hashed n-gram log-linear model). Uses the hashing trick to map all suffix n-grams (lengths 1..16) of the 16-byte context into a fixed-size weight matrix, trained discriminatively with AdaGrad. This captures long-range dependencies without Kneser-Ney's sparsity issues; hashing acts as implicit regularization. If dev accuracy does not exceed 0.5157 (label-kn), the approach fails.
```

```python
"""Hashed n-gram log-linear model for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Hashes all suffixes (lengths 1..16) of the 16-byte context into a table of size 2^B.
Trains with AdaGrad on full train after choosing B and lr on last 20% (tuning split).
Exports: magic 0x48415348, B, C; float32 bias[C]; float32 table[2^B][C] (row-major)."""
import json, math, struct, sys

import numpy as np

SEED = 1
EPOCHS = 5
BATCH = 64
CANDIDATE_BITS = [15, 16, 17, 18]   # hash table size = 2^B
CANDIDATE_LR = [0.1, 0.05, 0.01, 0.005]

MAGIC = 0x48415348  # "HASH"
FNV_OFFSET = 0x811c9dc5
FNV_PRIME = 0x01000193


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fnv1a_hash(bytes_arr, length):
    """Return 32-bit FNV-1a hash of first `length` bytes of bytes_arr."""
    h = FNV_OFFSET
    for b in bytes_arr[:length]:
        h ^= b
        h = (h * FNV_PRIME) & 0xffffffff
    return h


def precompute_hashes(X):
    """X: (n, 16) uint8. Return (n, 16) uint32 hashes for suffixes length 1..16."""
    n = X.shape[0]
    H = np.zeros((n, 16), dtype=np.uint32)
    for i in range(n):
        row = X[i]
        for L in range(1, 17):
            H[i, L-1] = fnv1a_hash(row[16-L:], L)
    return H


def train_eval(X_hash, y, C, B, lr, epochs, batch, rng, tune_mask=None):
    """Train on X_hash[~tune_mask], evaluate on X_hash[tune_mask] if given.
    Returns (accuracy, W, b) where W shape (2^B, C), b shape (C,)."""
    H = 1 << B
    W = np.zeros((H, C), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
    G_W = np.zeros((H, C), dtype=np.float32)
    G_b = np.zeros(C, dtype=np.float32)

    if tune_mask is not None:
        train_idx = np.where(~tune_mask)[0]
        tune_idx = np.where(tune_mask)[0]
    else:
        train_idx = np.arange(len(y))
        tune_idx = None

    n_train = len(train_idx)
    for ep in range(epochs):
        order = rng.permutation(n_train)
        for s in range(0, n_train, batch):
            idx = train_idx[order[s:s+batch]]
            batch_hashes = X_hash[idx]          # (b, 16)
            batch_y = y[idx]                    # (b,)
            bsz = len(idx)

            # Forward: accumulate logits
            logits = np.zeros((bsz, C), dtype=np.float32)
            logits += b
            for L in range(16):
                h = batch_hashes[:, L] & (H - 1)
                logits += W[h]

            # Softmax
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # Gradient: probs - one_hot
            grad = probs
            grad[np.arange(bsz), batch_y] -= 1.0
            grad /= bsz

            # AdaGrad update
            G_b += grad.sum(axis=0) ** 2
            b -= lr * grad.sum(axis=0) / (np.sqrt(G_b) + 1e-8)

            for L in range(16):
                h = batch_hashes[:, L] & (H - 1)
                # accumulate gradient per hash bucket
                # Use np.add.at for unsorted indices with repeats
                np.add.at(G_W, h, grad ** 2)
                np.add.at(W, h, -lr * grad / (np.sqrt(G_W[h]) + 1e-8))

    if tune_idx is not None:
        # Evaluate on tuning split
        tune_hashes = X_hash[tune_idx]
        tune_y = y[tune_idx]
        tsz = len(tune_idx)
        logits = np.zeros((tsz, C), dtype=np.float32)
        logits += b
        for L in range(16):
            h = tune_hashes[:, L] & (H - 1)
            logits += W[h]
        pred = logits.argmax(axis=1)
        acc = (pred == tune_y).mean()
        return acc, W, b
    return 0.0, W, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(y)

    # Split: last 20% for tuning
    split = int(0.8 * n)
    tune_mask = np.zeros(n, dtype=bool)
    tune_mask[split:] = True

    # Precompute hashes for all examples
    X_hash = precompute_hashes(X)

    rng = np.random.default_rng(SEED)

    # Grid search on tuning split
    best_acc = -1.0
    best_B = CANDIDATE_BITS[0]
    best_lr = CANDIDATE_LR[0]
    for B in CANDIDATE_BITS:
        for lr in CANDIDATE_LR:
            acc, _, _ = train_eval(X_hash, y, C, B, lr, EPOCHS, BATCH, rng, tune_mask)
            if acc > best_acc:
                best_acc = acc
                best_B = B
                best_lr = lr

    # Retrain on full train
    _, W, b = train_eval(X_hash, y, C, best_B, best_lr, EPOCHS, BATCH, rng, tune_mask=None)

    # Write weights.bin
    H = 1 << best_B
    out = struct.pack("<III", MAGIC, best_B, C)
    out += b.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Hashed n-gram log-linear model inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..C-1).
 * Weights format: magic(0x48415348), B, C; float32 bias[C]; float32 table[2^B][C]. */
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

static uint32_t fnv1a(const unsigned char *data, int len) {
    uint32_t h = 0x811c9dc5;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x01000193;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x48415348) { fprintf(stderr, "bad weights\n"); return 3; }
    int B = hd[1], C = hd[2];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    size_t H = 1u << B;
    size_t expected = 12 + (size_t)C * 4 + H * (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 3);
    const float *table = bias + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        for (int c = 0; c < C; c++) logits[c] = bias[c];
        for (int L = 1; L <= 16; L++) {
            uint32_t h = fnv1a(xi + 16 - L, L) & (H - 1);
            const float *row = table + (size_t)h * C;
            for (int c = 0; c < C; c++) logits[c] += row[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```