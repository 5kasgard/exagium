```hypothesis
Family: label-ngramnn (n-gram counts + tiny neural interpolator). 
Why: Kneser-Ney excels at fixed-order smoothing but cannot condition mixing weights on the full 16-byte context. This model stores exact suffix counts for orders 1–5 (≈100k unique n-grams) and feeds their log-counts plus learned 8-d character embeddings into a 2-layer MLP (32 hidden units). The neural net learns context-dependent interpolation of n-gram statistics and longer-range patterns, beating pure n-gram smoothing at similar inference cost (≈6k MACs/item). 
Failure signal: If dev accuracy ≤0.5157, neural interpolation of low-order counts is insufficient for this task's long-range structure.
```

```python
"""label-ngramnn: n-gram count features + tiny MLP with character embeddings.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, numpy+stdlib only."""
import json, math, struct, sys
from array import array

import numpy as np

SEED = 1
EMBED_DIM = 8
HIDDEN_DIM = 32
MAX_ORDER = 5
CONTEXT_LEN = 16
VOCAB_SIZE = 65
BATCH = 64
LR = 1e-3
EPOCHS = 20
L2 = 1e-5

MAGIC = 0x4E474D4E  # 'NGMN'
VERSION = 1

def read_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def pack_ngram(indices, n):
    """Pack n class indices (0..64) into uint64, little-endian byte order."""
    v = 0
    for idx in reversed(indices):
        v = (v << 6) | idx  # 6 bits per char (0..63), 65 fits
    return v

def main():
    card = json.load(open(sys.argv[1]))
    class_chars = card["class_chars"]
    # Build byte_value -> class_index mapping
    byte_to_class = np.full(256, 255, dtype=np.uint8)
    for ci, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = ci

    # Load data
    contexts = read_records(sys.argv[2])  # list of 16-byte sequences
    targets = [r[0] for r in read_records(sys.argv[3])]  # list of 1-byte targets
    N = len(contexts)
    assert N == len(targets) == 24000
    # Convert contexts to class indices
    X = np.zeros((N, CONTEXT_LEN), dtype=np.uint8)
    for i, ctx in enumerate(contexts):
        X[i] = byte_to_class[np.frombuffer(ctx, dtype=np.uint8)]
    y = np.array([byte_to_class[t] for t in targets], dtype=np.int64)

    # Build n-gram count dictionaries for orders 1..MAX_ORDER
    ngram_counts = [{} for _ in range(MAX_ORDER)]
    for i in range(N):
        ctx = X[i]
        for n in range(1, MAX_ORDER+1):
            key = pack_ngram(ctx[-n:], n)
            ngram_counts[n-1][key] = ngram_counts[n-1].get(key, 0) + 1

    # Convert to sorted arrays for binary search in C
    ngram_arrays = []
    for n in range(1, MAX_ORDER+1):
        items = sorted(ngram_counts[n-1].items())
        keys = np.array([k for k,_ in items], dtype=np.uint64)
        vals = np.array([v for _,v in items], dtype=np.uint32)
        ngram_arrays.append((keys, vals))

    # MLP dimensions
    input_dim = CONTEXT_LEN * EMBED_DIM + MAX_ORDER
    # Initialize weights
    rng = np.random.default_rng(SEED)
    # Embedding: VOCAB_SIZE x EMBED_DIM
    embed = (rng.normal(0, 0.01, (VOCAB_SIZE, EMBED_DIM))).astype(np.float32)
    # Layer 1: input_dim -> HIDDEN_DIM
    W1 = (rng.normal(0, math.sqrt(2.0/input_dim), (input_dim, HIDDEN_DIM))).astype(np.float32)
    b1 = np.zeros(HIDDEN_DIM, dtype=np.float32)
    # Layer 2: HIDDEN_DIM -> VOCAB_SIZE
    W2 = (rng.normal(0, math.sqrt(2.0/HIDDEN_DIM), (HIDDEN_DIM, VOCAB_SIZE))).astype(np.float32)
    b2 = np.zeros(VOCAB_SIZE, dtype=np.float32)

    params = [embed, W1, b1, W2, b2]
    param_names = ['embed', 'W1', 'b1', 'W2', 'b2']

    # Adam state
    m = [np.zeros_like(p, dtype=np.float32) for p in params]
    v = [np.zeros_like(p, dtype=np.float32) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute count features for all training examples (log(count+1))
    count_feats = np.zeros((N, MAX_ORDER), dtype=np.float32)
    for n in range(1, MAX_ORDER+1):
        keys_arr, vals_arr = ngram_arrays[n-1]
        # Build dict for fast lookup
        d = dict(zip(keys_arr, vals_arr))
        for i in range(N):
            key = pack_ngram(X[i, -n:], n)
            cnt = d.get(key, 0)
            count_feats[i, n-1] = math.log(cnt + 1.0)

    # Training loop
    indices = np.arange(N)
    for epoch in range(EPOCHS):
        rng.shuffle(indices)
        for start in range(0, N, BATCH):
            idx = indices[start:start+BATCH]
            x_idx = X[idx]          # (B, 16)
            y_batch = y[idx]        # (B,)
            c_feats = count_feats[idx]  # (B, 5)

            # Embedding lookup
            emb = embed[x_idx]      # (B, 16, 8)
            emb_flat = emb.reshape(len(idx), -1)  # (B, 128)
            # Concatenate
            x = np.concatenate([emb_flat, c_feats], axis=1).astype(np.float32)  # (B, 133)

            # Forward
            h = x @ W1 + b1         # (B, H)
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2  # (B, 65)
            # Softmax + cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradient on logits
            grad_logits = probs
            grad_logits[np.arange(len(y_batch)), y_batch] -= 1.0
            grad_logits /= len(y_batch)

            # Backprop
            grad_W2 = h_relu.T @ grad_logits
            grad_b2 = grad_logits.sum(axis=0)
            grad_h_relu = grad_logits @ W2.T
            grad_h = grad_h_relu * (h > 0)
            grad_W1 = x.T @ grad_h
            grad_b1 = grad_h.sum(axis=0)
            # Embedding gradients
            grad_emb_flat = grad_h @ W1.T  # (B, 128)
            grad_emb = grad_emb_flat.reshape(len(idx), CONTEXT_LEN, EMBED_DIM)
            grad_embed = np.zeros_like(embed)
            np.add.at(grad_embed, x_idx, grad_emb)

            # L2 regularization on weights (not embeddings or biases)
            grad_W1 += L2 * W1
            grad_W2 += L2 * W2

            grads = [grad_embed, grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1**t)
                v_hat = v[i] / (1 - beta2**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    with open(sys.argv[4], "wb") as f:
        # Header
        f.write(struct.pack("<II", MAGIC, VERSION))
        f.write(struct.pack("<IIIIII", EMBED_DIM, HIDDEN_DIM, MAX_ORDER, CONTEXT_LEN, VOCAB_SIZE, MAX_ORDER))
        # num_ngrams per order
        for n in range(MAX_ORDER):
            f.write(struct.pack("<I", len(ngram_arrays[n][0])))
        # byte_to_class mapping (256 bytes)
        f.write(byte_to_class.tobytes())
        # N-gram arrays: for each order, keys (uint64) then counts (uint32)
        for n in range(MAX_ORDER):
            keys, vals = ngram_arrays[n]
            f.write(keys.astype('<Q').tobytes())
            f.write(vals.astype('<I').tobytes())
        # Embedding matrix (VOCAB_SIZE x EMBED_DIM) row-major float32
        f.write(embed.astype('<f4').tobytes())
        # MLP weights
        f.write(W1.astype('<f4').tobytes())
        f.write(b1.astype('<f4').tobytes())
        f.write(W2.astype('<f4').tobytes())
        f.write(b2.astype('<f4').tobytes())

if __name__ == "__main__":
    main()
```

```c
/* label-ngramnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (raw ASCII). Output record: 1 byte class index (0..64). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

/* Binary search in sorted uint64 array. Returns count or 0 if not found. */
static uint32_t bsearch_count(const uint64_t *keys, const uint32_t *vals, uint32_t n, uint64_t key) {
    uint32_t lo = 0, hi = n;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (keys[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    if (lo < n && keys[lo] == key) return vals[lo];
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* Parse header */
    uint32_t *hdr = (uint32_t *)wb;
    if (nw < 40 || hdr[0] != 0x4E474D4E || hdr[1] != 1) { fprintf(stderr, "bad weights magic/version\n"); return 3; }
    uint32_t embed_dim = hdr[2], hidden_dim = hdr[3], max_order = hdr[4], context_len = hdr[5], vocab_size = hdr[6], num_orders = hdr[7];
    if (max_order != 5 || context_len != 16 || vocab_size != 65 || embed_dim != 8 || hidden_dim != 32) {
        fprintf(stderr, "unexpected architecture constants\n"); return 3;
    }
    uint32_t *num_ngrams = hdr + 8;
    unsigned char *byte_to_class = wb + 8*4 + num_orders*4;  // after header and num_ngrams
    unsigned char *ptr = byte_to_class + 256;

    /* Load n-gram arrays */
    const uint64_t *ngram_keys[5];
    const uint32_t *ngram_vals[5];
    for (int o = 0; o < num_orders; o++) {
        uint32_t cnt = num_ngrams[o];
        ngram_keys[o] = (const uint64_t *)ptr; ptr += cnt * 8;
        ngram_vals[o] = (const uint32_t *)ptr; ptr += cnt * 4;
    }

    /* Embedding matrix: vocab_size x embed_dim */
    const float *embed = (const float *)ptr; ptr += vocab_size * embed_dim * 4;
    /* MLP weights */
    int input_dim = context_len * embed_dim + max_order;  // 128 + 5 = 133
    const float *W1 = (const float *)ptr; ptr += input_dim * hidden_dim * 4;
    const float *b1 = (const float *)ptr; ptr += hidden_dim * 4;
    const float *W2 = (const float *)ptr; ptr += hidden_dim * vocab_size * 4;
    const float *b2 = (const float *)ptr; ptr += vocab_size * 4;

    /* Validate total size */
    if (ptr != wb + nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    /* Allocate buffers */
    float *input_vec = (float *)malloc(input_dim * sizeof(float));
    float *hidden = (float *)malloc(hidden_dim * sizeof(float));
    float *logits = (float *)malloc(vocab_size * sizeof(float));
    if (!input_vec || !hidden || !logits) { fprintf(stderr, "OOM\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != context_len) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, context_len); return 3; }

        /* Convert 16 raw bytes to class indices */
        uint8_t cls[16];
        for (int j = 0; j < context_len; j++) {
            uint8_t c = byte_to_class[xi[j]];
            if (c >= vocab_size) { fprintf(stderr, "invalid byte %d at pos %d\n", xi[j], j); return 3; }
            cls[j] = c;
        }

        /* Compute count features: log(count+1) for orders 1..5 */
        for (int o = 0; o < max_order; o++) {
            int n = o + 1;
            uint64_t key = 0;
            for (int j = n-1; j >= 0; j--) key = (key << 6) | cls[context_len - n + j];
            uint32_t cnt = bsearch_count(ngram_keys[o], ngram_vals[o], num_ngrams[o], key);
            input_vec[context_len * embed_dim + o] = logf((float)cnt + 1.0f);
        }

        /* Embedding lookup */
        for (int j = 0; j < context_len; j++) {
            const float *e = embed + cls[j] * embed_dim;
            float *dst = input_vec + j * embed_dim;
            for (int d = 0; d < embed_dim; d++) dst[d] = e[d];
        }

        /* Layer 1: input_vec (133) -> hidden (32) with ReLU */
        for (int h = 0; h < hidden_dim; h++) {
            float sum = b1[h];
            for (int d = 0; d < input_dim; d++) sum += input_vec[d] * W1[d * hidden_dim + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        /* Layer 2: hidden (32) -> logits (65) */
        for (int c = 0; c < vocab_size; c++) {
            float sum = b2[c];
            for (int h = 0; h < hidden_dim; h++) sum += hidden[h] * W2[h * vocab_size + c];
            logits[c] = sum;
        }

        /* Argmax */
        unsigned char best = 0;
        float best_val = logits[0];
        for (int c = 1; c < vocab_size; c++) if (logits[c] > best_val) { best_val = logits[c]; best = (unsigned char)c; }

        put_rec(stdout, &best, 1);
    }
    return 0;
}
```