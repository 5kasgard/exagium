```hypothesis
Family: hashed-ngram – a linear model over hashed suffix n-grams (lengths 1..16) of the 16-byte context.
Why: Like Kneser-Ney it uses variable-length context, but learns weights discriminatively and shares statistics via hashing; inference is 16 hash lookups + vector adds.
Failure: If dev accuracy < 0.50, hash collisions or linear limitation outweigh n-gram flexibility.
```
```python
"""Hashed n-gram linear model for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x484E474D ("HNGM"), int32 buckets, classes, ctx_len; then float32[buckets][classes] row-major."""
import json, math, struct, sys

import numpy as np

# Fixed FNV-1a 32-bit parameters
FNV_OFFSET = 0x811c9dc5
FNV_PRIME  = 0x01000193
SEED = 1
LR0 = 0.05
L2 = 1e-4
BATCH = 256
EPOCHS_TUNE = 10
EPOCHS_FULL = 20
LR_DECAY = 0.9
BUCKET_CANDIDATES = [1 << b for b in range(18, 22)]  # 2^18 .. 2^21

def fnv1a_32(arr, start, length):
    h = FNV_OFFSET
    for i in range(start, start + length):
        h ^= arr[i]
        h = (h * FNV_PRIME) & 0xffffffff
    return h

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def precompute_buckets(X, buckets):
    """X: (n, 16) uint8 -> (n, 16) int32 bucket indices for suffixes length 1..16"""
    n = X.shape[0]
    out = np.empty((n, 16), dtype=np.int32)
    for i in range(n):
        row = X[i]
        for L in range(1, 17):          # suffix length
            h = fnv1a_32(row, 16 - L, L)
            out[i, L - 1] = h % buckets
    return out

def train_eval(W, buckets_idx, y, lr, l2, batch, epochs, rng, tune=False):
    """If tune=True, return accuracy on the given set (no weight update)."""
    n = buckets_idx.shape[0]
    C = W.shape[1]
    if tune:
        correct = 0
        for s in range(0, n, batch):
            idx = slice(s, min(s + batch, n))
            bidx = buckets_idx[idx]
            logits = np.sum(W[bidx], axis=1)           # (b, C)
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            pred = probs.argmax(axis=1)
            correct += (pred == y[idx]).sum()
        return correct / n
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            bidx = buckets_idx[idx]                     # (b, 16)
            yy = y[idx]
            # forward
            W_g = W[bidx]                               # (b, 16, C)
            logits = np.sum(W_g, axis=1)                # (b, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # gradient
            grad = probs
            grad[np.arange(len(yy)), yy] -= 1.0
            grad /= len(yy)
            # L2 on gathered weights
            grad_reg = l2 * W_g
            total_grad = grad[:, np.newaxis, :] + grad_reg   # (b, 16, C)
            # flatten and accumulate per bucket
            flat_idx = bidx.ravel()
            flat_grad = total_grad.reshape(-1, C)
            ord_ = np.argsort(flat_idx)
            sidx = flat_idx[ord_]
            sgrad = flat_grad[ord_]
            uniq, starts = np.unique(sidx, return_index=True)
            grad_sum = np.add.reduceat(sgrad, starts, axis=0)
            W[uniq] -= lr * grad_sum
        lr *= LR_DECAY

def main():
    card = json.load(open(sys.argv[1]))
    ctx_len = card["input"]["bytes"]          # 16
    C = card["classes"]                       # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, ctx_len)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    tune_sz = n // 5
    train_sz = n - tune_sz
    X_train, X_tune = X[:train_sz], X[train_sz:]
    y_train, y_tune = y[:train_sz], y[train_sz:]

    rng = np.random.default_rng(SEED)
    best_acc, best_buckets = -1.0, BUCKET_CANDIDATES[0]
    for buckets in BUCKET_CANDIDATES:
        print(f"Trying buckets={buckets}", file=sys.stderr)
        W = np.zeros((buckets, C), dtype=np.float32)
        bidx_train = precompute_buckets(X_train, buckets)
        bidx_tune = precompute_buckets(X_tune, buckets)
        train_eval(W, bidx_train, y_train, LR0, L2, BATCH, EPOCHS_TUNE, rng)
        acc = train_eval(W, bidx_tune, y_tune, 0, 0, BATCH, 0, rng, tune=True)
        print(f"  tune acc={acc:.4f}", file=sys.stderr)
        if acc > best_acc:
            best_acc, best_buckets = acc, buckets

    print(f"Best buckets={best_buckets} (acc={best_acc:.4f})", file=sys.stderr)
    # Retrain on full data
    W = np.zeros((best_buckets, C), dtype=np.float32)
    bidx_full = precompute_buckets(X, best_buckets)
    train_eval(W, bidx_full, y, LR0, L2, BATCH, EPOCHS_FULL, rng)

    # Write weights
    magic = 0x484E474D  # "HNGM"
    hdr = struct.pack("<4i", magic, best_buckets, C, ctx_len)
    open(sys.argv[4], "wb").write(hdr + W.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```
```c
/* Hashed n-gram linear model inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte class index. */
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

/* FNV-1a 32-bit */
static uint32_t fnv1a(const unsigned char *data, int len) {
    uint32_t h = 0x811c9dc5u;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x01000193u;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x484E474D) { fprintf(stderr, "bad weights\n"); return 3; }
    int buckets = hd[1], C = hd[2], ctx_len = hd[3];
    if (C < 1 || C > 256 || ctx_len != 16 ||
        nw != 16 + 4L * buckets * C) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != ctx_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, ctx_len); return 3; }
        memset(scores, 0, sizeof(float) * C);
        for (int L = 1; L <= ctx_len; L++) {
            uint32_t h = fnv1a(xi + ctx_len - L, L);
            int bucket = h % (uint32_t)buckets;
            const float *w = W + (long)bucket * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```