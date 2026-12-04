```hypothesis
Family: label-ngram-linear (linear model on hashed character n-grams up to length 3).
Why: The task is character-level next-byte prediction with 16-byte context. Kneser-Ney (label-kn) captures n-gram statistics via smoothing; a discriminative linear model over hashed n-grams (unigrams, bigrams, trigrams) directly optimizes cross-entropy and can model interactions beyond fixed-order smoothing. With a moderate hash size (32768) and Adam training, it should exceed 0.5157 dev accuracy. Failure: dev accuracy below 0.50 indicates the linear model cannot capture the necessary structure.
```

```python
"""label-ngram-linear: linear model on hashed character n-grams (orders 1..3) for next-byte prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Weights format: magic 0x4E474C31, d, H, C, max_order; float32 W[H, C], b[C] (little-endian)."""
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
H = 32768            # hash table size
MAX_ORDER = 3        # max n-gram length
SEED = 1
LR = 0.01
L2 = 1e-5
BATCH = 256
EPOCHS = 15
FNV_OFFSET = 0x811c9dc5
FNV_PRIME = 0x01000193

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def hash_ngram(ngram_bytes):
    """FNV-1a 32-bit hash, returns index in [0, H-1]."""
    h = FNV_OFFSET
    for b in ngram_bytes:
        h ^= b
        h = (h * FNV_PRIME) & 0xFFFFFFFF
    return h % H

def extract_features(context_bytes):
    """Return list of hashed feature indices for a 16-byte context."""
    feats = []
    n = len(context_bytes)
    for order in range(1, MAX_ORDER + 1):
        for i in range(n - order + 1):
            feats.append(hash_ngram(context_bytes[i:i+order]))
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # Load data
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    n = len(X_recs)
    assert all(len(r) == d for r in X_recs)
    y = np.array([r[0] for r in y_recs], dtype=np.int64)

    # Precompute feature indices for all examples
    print("Extracting features...", file=sys.stderr)
    all_feats = [extract_features(rec) for rec in X_recs]
    # Convert to flat arrays for vectorized gradient accumulation
    feat_lens = [len(f) for f in all_feats]
    total_feats = sum(feat_lens)
    flat_feats = np.empty(total_feats, dtype=np.int32)
    example_idx = np.empty(total_feats, dtype=np.int32)
    pos = 0
    for ex_idx, f in enumerate(all_feats):
        L = len(f)
        flat_feats[pos:pos+L] = f
        example_idx[pos:pos+L] = ex_idx
        pos += L

    # Initialize weights
    rng = np.random.default_rng(SEED)
    W = rng.normal(0, 0.01, size=(H, C)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    # Adam state
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    indices = np.arange(n)
    for epoch in range(EPOCHS):
        rng.shuffle(indices)
        for start in range(0, n, BATCH):
            batch_idx = indices[start:start+BATCH]
            if len(batch_idx) == 0:
                continue
            # Gather features for this batch
            mask = np.isin(example_idx, batch_idx)
            batch_feats = flat_feats[mask]
            batch_ex = example_idx[mask]
            # Map global example indices to local 0..B-1
            local_map = {ex: i for i, ex in enumerate(batch_idx)}
            local_ex = np.array([local_map[ex] for ex in batch_ex], dtype=np.int32)
            B = len(batch_idx)
            # Forward: logits = sum W[feat] + b
            logits = np.zeros((B, C), dtype=np.float32)
            np.add.at(logits, local_ex, W[batch_feats])
            logits += b
            # Softmax
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradient: probs - one_hot
            grad = probs
            grad[np.arange(B), y[batch_idx]] -= 1.0
            grad /= B
            # L2 regularization on W
            # Accumulate gradients for W
            grad_W = np.zeros_like(W)
            np.add.at(grad_W, batch_feats, grad[local_ex])
            grad_W += L2 * W
            grad_b = grad.sum(axis=0)
            # Adam update
            t += 1
            mW = beta1 * mW + (1 - beta1) * grad_W
            vW = beta2 * vW + (1 - beta2) * (grad_W * grad_W)
            mb = beta1 * mb + (1 - beta1) * grad_b
            vb = beta2 * vb + (1 - beta2) * (grad_b * grad_b)
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + eps)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + eps)
        print(f"Epoch {epoch+1}/{EPOCHS} done", file=sys.stderr)

    # Write weights
    magic = 0x4E474C31  # "NGL1"
    header = struct.pack("<5i", magic, d, H, C, MAX_ORDER)
    # W is (H, C) row-major, b is (C,)
    out = header + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)
    print(f"Written weights: {len(out)} bytes", file=sys.stderr)

if __name__ == "__main__":
    main()
```

```c
/* label-ngram-linear inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64).
 * Weights format: magic 0x4E474C31, int32 d, H, C, max_order; float32 W[H][C], b[C]. */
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

static uint32_t fnv1a_hash(const unsigned char *data, int len) {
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4E474C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], max_order = hd[4];
    if (d != 16 || C != 65 || max_order != 3 || H != 32768) {
        fprintf(stderr, "unexpected weights parameters: d=%d H=%d C=%d max_order=%d\n", d, H, C, max_order);
        return 3;
    }
    long expected = 20L + 4L * ((long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *W = (const float *)(hd + 5);
    const float *b = W + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize with bias
        for (int c = 0; c < C; c++) scores[c] = b[c];

        // Unigrams, bigrams, trigrams
        for (int order = 1; order <= max_order; order++) {
            for (int start = 0; start <= d - order; start++) {
                uint32_t h = fnv1a_hash(xi + start, order) % (uint32_t)H;
                const float *wrow = W + (long)h * C;
                for (int c = 0; c < C; c++) scores[c] += wrow[c];
            }
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        float best_score = scores[0];
        for (int c = 1; c < C; c++) {
            if (scores[c] > best_score) {
                best_score = scores[c];
                best = (unsigned char)c;
            }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```