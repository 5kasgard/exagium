```hypothesis
Family: label-hashngram (hashed character n-gram linear model). It extracts all n-grams (length 1..5) from the 16-byte context, hashes them into a large embedding table (1M entries, 32-dim), sums the embeddings, and predicts with a linear layer. This captures the same n-gram statistics as Kneser-Ney but with a discriminative objective and distributed representations, allowing generalization across similar n-grams and learned weighting of different lengths. It should beat label-kn (0.5157) because it avoids Kneser-Ney's independence assumptions and can model interactions via the embedding space. If dev accuracy ≤0.51, the hypothesis fails.
```

```python
"""Hashed n-gram linear model for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Hashes all character n-grams (1..5) from 16-byte context into a fixed-size embedding table,
sums embeddings, and trains a linear classifier with Adam."""
import json, struct, sys, math

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
HASH_BITS = 20                 # 1,048,576 buckets
EMBED_DIM = 32
MAX_NGRAM = 5
CONTEXT_LEN = 16
SEED = 1
LR = 0.01
L2 = 1e-5
BATCH = 256
EPOCHS = 5
FNV_OFFSET = 0x811c9dc5
FNV_PRIME = 0x01000193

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

def all_ngram_hashes(ctx: bytes):
    """Return list of hash indices for all n-grams (1..MAX_NGRAM) in ctx."""
    hashes = []
    for n in range(1, MAX_NGRAM + 1):
        for start in range(0, CONTEXT_LEN - n + 1):
            h = fnv1a_32(ctx[start:start+n])
            hashes.append(h & ((1 << HASH_BITS) - 1))
    return np.array(hashes, dtype=np.uint32)

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == CONTEXT_LEN
    C = card["classes"]
    train_ctxs = records(sys.argv[2])
    train_keys = records(sys.argv[3])
    n = len(train_ctxs)
    assert n == len(train_keys)
    y = np.array([k[0] for k in train_keys], dtype=np.int64)

    # Precompute n-gram hashes for each training example
    print("Precomputing n-gram hashes...", file=sys.stderr)
    all_hashes = [all_ngram_hashes(ctx) for ctx in train_ctxs]

    hash_size = 1 << HASH_BITS
    rng = np.random.default_rng(SEED)
    # Embeddings: (hash_size, EMBED_DIM)
    emb = rng.normal(0, 0.01, size=(hash_size, EMBED_DIM)).astype(np.float32)
    # Output layer: (EMBED_DIM, C)
    W = rng.normal(0, 0.01, size=(EMBED_DIM, C)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    # Adam state
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def softmax_cross_entropy_grad(logits, labels):
        # logits: (B, C), labels: (B,)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(labels)), labels] -= 1.0
        return probs / len(labels)  # (B, C)

    indices = np.arange(n)
    for epoch in range(EPOCHS):
        rng.shuffle(indices)
        for start in range(0, n, BATCH):
            batch_idx = indices[start:start+BATCH]
            B = len(batch_idx)
            # Sum embeddings for each example
            x_sum = np.zeros((B, EMBED_DIM), dtype=np.float32)
            for i, idx in enumerate(batch_idx):
                h = all_hashes[idx]
                x_sum[i] = emb[h].sum(axis=0)
            # Forward
            logits = x_sum @ W + b  # (B, C)
            # Loss gradient
            grad_logits = softmax_cross_entropy_grad(logits, y[batch_idx]).astype(np.float32)
            # Gradients
            grad_W = x_sum.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(axis=0)
            grad_x_sum = grad_logits @ W.T  # (B, EMBED_DIM)
            # Accumulate embedding gradients
            grad_emb = np.zeros_like(emb)
            for i, idx in enumerate(batch_idx):
                h = all_hashes[idx]
                np.add.at(grad_emb, h, grad_x_sum[i])
            grad_emb += L2 * emb
            # Adam update
            t += 1
            for param, grad, m, v in [
                (emb, grad_emb, m_emb, v_emb),
                (W, grad_W, m_W, v_W),
                (b, grad_b, m_b, v_b)
            ]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    magic = 0x484E474C  # 'HGNL'
    header = struct.pack("<5I", magic, 1, hash_size, EMBED_DIM, MAX_NGRAM)
    out = header
    out += emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Hashed n-gram linear model inference: ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte (class index). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x484E474C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t version = hd[1];
    uint32_t hash_size = hd[2];
    uint32_t embed_dim = hd[3];
    uint32_t max_ngram = hd[4];
    if (version != 1 || max_ngram > 16) { fprintf(stderr, "bad weights version/max_ngram\n"); return 3; }
    const int CONTEXT_LEN = 16;
    const int C = 65;
    size_t expected = 20
        + (size_t)hash_size * embed_dim * 4
        + (size_t)embed_dim * C * 4
        + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: %ld vs %zu\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W = emb + (size_t)hash_size * embed_dim;
    const float *b = W + (size_t)embed_dim * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_sum = malloc(sizeof(float) * embed_dim);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != CONTEXT_LEN) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, CONTEXT_LEN); return 3; }
        memset(x_sum, 0, sizeof(float) * embed_dim);
        for (int n = 1; n <= (int)max_ngram; n++) {
            for (int start = 0; start <= CONTEXT_LEN - n; start++) {
                uint32_t h = fnv1a_32(xi + start, n) & (hash_size - 1);
                const float *e = emb + (size_t)h * embed_dim;
                for (int d = 0; d < (int)embed_dim; d++) x_sum[d] += e[d];
            }
        }
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int d = 0; d < (int)embed_dim; d++) sum += x_sum[d] * W[(size_t)d * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```