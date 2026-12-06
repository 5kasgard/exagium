```hypothesis
A feature-hashed neural n-gram model (label-hashnn) learns distributed representations of variable-order n-grams (1..5) via a fixed-size embedding table, then passes their summed embedding through a small ReLU MLP to predict the next character. This captures long-range dependencies like Kneser-Ney but with learned interpolation and generalization to unseen n-grams. It should beat 0.5157 dev accuracy; if dev accuracy < 0.50 or inference cost exceeds label-kn, the approach fails.
```

```python
"""Feature-hashed neural n-gram model for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: hash n-grams (orders 1..5) into a fixed table, sum embeddings,
one ReLU hidden layer, softmax output. Trained with Adam."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
MAX_ORDER = 5
TABLE_BITS = 18               # 2^18 = 262144 buckets
TABLE_SIZE = 1 << TABLE_BITS
EMBED_DIM = 32
HIDDEN_DIM = 64
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 10
FNV_OFFSET = 0x811c9dc5
FNV_PRIME = 0x01000193
MAGIC = 0x484E4E31            # 'HNN1'

def fnv1a_32(buf: bytes) -> int:
    h = FNV_OFFSET
    for b in buf:
        h ^= b
        h = (h * FNV_PRIME) & 0xFFFFFFFF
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
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    class_chars = card["class_chars"]
    char_to_idx = {c: i for i, c in enumerate(class_chars)}

    # Load training data
    X_bytes = records(sys.argv[2])      # list of 16-byte contexts
    y_bytes = records(sys.argv[3])      # list of 1-byte targets
    n = len(X_bytes)
    assert all(len(x) == d for x in X_bytes)
    assert all(len(y) == 1 for y in y_bytes)

    # Map bytes to class indices (0..64)
    X = np.zeros((n, d), dtype=np.uint8)
    y = np.zeros(n, dtype=np.int64)
    for i, xb in enumerate(X_bytes):
        for j, ch in enumerate(xb):
            X[i, j] = char_to_idx[chr(ch)]
        y[i] = char_to_idx[chr(y_bytes[i][0])]

    # Precompute all n-gram hashes for each context
    # For each example, we have sum_{order=1..MAX_ORDER} (d - order + 1) n-grams
    # We'll store as list of lists of bucket indices
    ngram_buckets = []
    for i in range(n):
        buckets = []
        ctx = X[i]
        for order in range(1, MAX_ORDER + 1):
            for start in range(d - order + 1):
                ng = bytes(ctx[start:start+order])
                h = fnv1a_32(ng)
                buckets.append(h & (TABLE_SIZE - 1))
        ngram_buckets.append(buckets)

    # Model parameters
    rng = np.random.default_rng(SEED)
    scale = math.sqrt(6.0 / EMBED_DIM)
    table = (rng.uniform(-scale, scale, (TABLE_SIZE, EMBED_DIM))).astype(np.float32)
    W1 = (rng.uniform(-scale, scale, (EMBED_DIM, HIDDEN_DIM))).astype(np.float32)
    b1 = np.zeros(HIDDEN_DIM, np.float32)
    W2 = (rng.uniform(-scale, scale, (HIDDEN_DIM, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [table, W1, b1, W2, b2]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, targets):
        # logits: (B, C), targets: (B,)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(targets)), targets] -= 1.0
        return probs.astype(np.float32) / len(targets)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            B = len(idx)
            # Accumulate embeddings for each example
            emb_sum = np.zeros((B, EMBED_DIM), dtype=np.float32)
            for b, ex_idx in enumerate(idx):
                buckets = ngram_buckets[ex_idx]
                emb_sum[b] = table[buckets].sum(axis=0)
            # Forward
            hidden = emb_sum @ W1 + b1
            hidden_relu = np.maximum(hidden, 0)
            logits = hidden_relu @ W2 + b2
            # Loss gradient
            g_logits = softmax_grad(logits, y[idx])
            # Backprop
            g_W2 = hidden_relu.T @ g_logits + L2 * W2
            g_b2 = g_logits.sum(axis=0)
            g_hidden_relu = g_logits @ W2.T
            g_hidden = g_hidden_relu * (hidden > 0)
            g_W1 = emb_sum.T @ g_hidden + L2 * W1
            g_b1 = g_hidden.sum(axis=0)
            g_emb_sum = g_hidden @ W1.T
            # Scatter g_emb_sum back to table
            g_table = np.zeros_like(table)
            for b, ex_idx in enumerate(idx):
                buckets = ngram_buckets[ex_idx]
                np.add.at(g_table, buckets, g_emb_sum[b])
            g_table += L2 * table
            grads = [g_table, g_W1, g_b1, g_W2, g_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Order: magic, d, MAX_ORDER, TABLE_BITS, EMBED_DIM, HIDDEN_DIM, C
    # Then table, W1, b1, W2, b2 (all float32 little-endian)
    header = struct.pack("<7i", MAGIC, d, MAX_ORDER, TABLE_BITS, EMBED_DIM, HIDDEN_DIM, C)
    body = (table.astype("<f4").tobytes() +
            W1.astype("<f4").tobytes() +
            b1.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() +
            b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* Feature-hashed neural n-gram inference: ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte (class index).
 * Weights format: see train.py. */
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

/* FNV-1a 32-bit */
static uint32_t fnv1a_32(const unsigned char *buf, int len) {
    uint32_t h = 0x811c9dc5;
    for (int i = 0; i < len; i++) {
        h ^= buf[i];
        h *= 0x01000193;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 28) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x484E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], max_order = hd[2], table_bits = hd[3], embed_dim = hd[4], hidden_dim = hd[5], C = hd[6];
    if (d != 16 || max_order != 5 || table_bits != 18 || embed_dim != 32 || hidden_dim != 64 || C != 65) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    int TABLE_SIZE = 1 << table_bits;
    long expected = 28 + 4L * (TABLE_SIZE * embed_dim + embed_dim * hidden_dim + hidden_dim + hidden_dim * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    float *table = (float *)(wbuf + 28);
    float *W1 = table + (long)TABLE_SIZE * embed_dim;
    float *b1 = W1 + (long)embed_dim * hidden_dim;
    float *W2 = b1 + hidden_dim;
    float *b2 = W2 + (long)hidden_dim * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * embed_dim);
    float *hidden = malloc(sizeof(float) * hidden_dim);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Zero emb_sum
        for (int e = 0; e < embed_dim; e++) emb_sum[e] = 0.0f;

        // Accumulate n-gram embeddings
        for (int order = 1; order <= max_order; order++) {
            for (int start = 0; start <= d - order; start++) {
                uint32_t h = fnv1a_32(xi + start, order);
                int bucket = h & (TABLE_SIZE - 1);
                const float *row = table + (long)bucket * embed_dim;
                for (int e = 0; e < embed_dim; e++) emb_sum[e] += row[e];
            }
        }

        // Hidden layer: ReLU(emb_sum @ W1 + b1)
        for (int h = 0; h < hidden_dim; h++) {
            float sum = b1[h];
            for (int e = 0; e < embed_dim; e++) sum += emb_sum[e] * W1[(long)e * hidden_dim + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer: hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < hidden_dim; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_sum); free(hidden); free(logits);
    return 0;
}
```