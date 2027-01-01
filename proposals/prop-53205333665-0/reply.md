```hypothesis
Family: label-hash-embed-ngram (hashed n-gram embeddings + one-hidden-layer MLP).
Why: Combines n-gram statistics (capturing local sequential patterns) with neural embeddings (generalization across similar n-grams) and a non-linear MLP (context integration). Hashing allows a large effective n-gram vocabulary without explicit storage. Should beat Kneser-Ney by learning distributed representations of variable-length n-grams while retaining n-gram's local sensitivity.
Failure: If dev accuracy ≤ 0.5157, shows that hashed embeddings cannot match Kneser-Ney's optimal smoothing for this data size.
```

```python
"""label-hash-embed-ngram: hashed n-gram embeddings + MLP.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys
import numpy as np

# Hyperparameters
SEED = 1
HASH_SIZE = 2048          # hash table size (power of two)
EMB_DIM = 32              # embedding dimension
HIDDEN = 64               # MLP hidden units
LR = 0.01
L2 = 1e-5
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 20
MAX_NGRAM = 4             # maximum n-gram length
FNV_OFFSET = 0x811c9dc5
FNV_PRIME = 0x01000193

def fnv1a_32(data: bytes) -> int:
    h = FNV_OFFSET
    for b in data:
        h ^= b
        h = (h * FNV_PRIME) & 0xffffffff
    return h

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def get_ngram_buckets(ctx: bytes):
    """Return list of hash buckets for all n-grams of length 1..MAX_NGRAM ending at each position."""
    buckets = []
    L = len(ctx)
    for i in range(L):
        for n in range(1, min(MAX_NGRAM, i+1)+1):
            ngram = ctx[i-n+1:i+1]
            h = fnv1a_32(ngram) & (HASH_SIZE - 1)
            buckets.append(h)
    return buckets

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 16
    C = card["classes"]         # 65
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    n = len(X_recs)
    assert all(len(r) == d for r in X_recs)
    y = np.array([r[0] for r in y_recs], dtype=np.int64)

    # Precompute buckets for all training examples
    print("Precomputing n-gram buckets...", file=sys.stderr)
    all_buckets = [get_ngram_buckets(rec) for rec in X_recs]

    # Initialize parameters
    rng = np.random.default_rng(SEED)
    emb = rng.normal(0, 0.01, (HASH_SIZE, EMB_DIM)).astype(np.float32)
    W1 = rng.normal(0, math.sqrt(2.0 / EMB_DIM), (EMB_DIM, HIDDEN)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / HIDDEN), (HIDDEN, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Training loop
    steps_per_epoch = max(1, n // BATCH)
    max_steps = min(MAX_EPOCHS * steps_per_epoch, math.ceil(SAMPLES / BATCH))
    print(f"Training {max_steps} steps...", file=sys.stderr)

    for step in range(max_steps):
        idx = rng.choice(n, BATCH, replace=False)
        # Build batch embeddings
        batch_emb = np.zeros((BATCH, EMB_DIM), np.float32)
        bucket_counts = [{} for _ in range(BATCH)]  # list of dict bucket->count
        for b, i in enumerate(idx):
            for bucket in all_buckets[i]:
                bucket_counts[b][bucket] = bucket_counts[b].get(bucket, 0) + 1
            for bucket, cnt in bucket_counts[b].items():
                batch_emb[b] += emb[bucket] * cnt

        # Forward
        hidden = batch_emb @ W1 + b1
        hidden_relu = np.maximum(hidden, 0)
        logits = hidden_relu @ W2 + b2
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

        # Loss (cross-entropy)
        loss = -np.log(probs[np.arange(BATCH), y[idx]] + 1e-12).mean()
        if step % 1000 == 0:
            print(f"Step {step}, loss {loss:.4f}", file=sys.stderr)

        # Backward
        dlogits = probs.copy()
        dlogits[np.arange(BATCH), y[idx]] -= 1.0
        dlogits /= BATCH

        # Gradients for W2, b2
        gW2 = hidden_relu.T @ dlogits + L2 * W2
        gb2 = dlogits.sum(axis=0)

        # Gradients for hidden_relu
        dhidden_relu = dlogits @ W2.T
        dhidden = dhidden_relu * (hidden > 0)

        # Gradients for W1, b1
        gW1 = batch_emb.T @ dhidden + L2 * W1
        gb1 = dhidden.sum(axis=0)

        # Gradients for embeddings (sparse)
        gemb = np.zeros_like(emb)
        for b, i in enumerate(idx):
            dh = dhidden[b]  # shape (EMB_DIM,)
            for bucket, cnt in bucket_counts[b].items():
                gemb[bucket] += dh * cnt
        gemb += L2 * emb

        grads = [gemb, gW1, gb1, gW2, gb2]

        # Adam update
        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m[i] = beta1 * m[i] + (1 - beta1) * gr
            v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
            m_hat = m[i] / (1 - beta1 ** t)
            v_hat = v[i] / (1 - beta2 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    magic = 0x48454E47  # "HENG"
    out = struct.pack("<5i", magic, HASH_SIZE, EMB_DIM, HIDDEN, C)
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)
    print("Done.", file=sys.stderr)

if __name__ == "__main__":
    main()
```

```c
/* label-hash-embed-ngram inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte (class index). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MAX_NGRAM 4
#define FNV_OFFSET 0x811c9dc5
#define FNV_PRIME 0x01000193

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

static uint32_t fnv1a_32(const unsigned char *data, int len) {
    uint32_t h = FNV_OFFSET;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= FNV_PRIME;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x48454E47) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int HASH_SIZE = hd[1], EMB_DIM = hd[2], HIDDEN = hd[3], C = hd[4];
    if (C < 1 || C > 256 || HASH_SIZE <= 0 || EMB_DIM <= 0 || HIDDEN <= 0) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    size_t expected = 20 + (size_t)HASH_SIZE * EMB_DIM * 4
                           + (size_t)EMB_DIM * HIDDEN * 4 + HIDDEN * 4
                           + (size_t)HIDDEN * C * 4 + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (size_t)HASH_SIZE * EMB_DIM;
    const float *b1 = W1 + (size_t)EMB_DIM * HIDDEN;
    const float *W2 = b1 + HIDDEN;
    const float *b2 = W2 + (size_t)HIDDEN * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * EMB_DIM);
    float *hidden = malloc(sizeof(float) * HIDDEN);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // Zero sum_emb
        memset(sum_emb, 0, EMB_DIM * sizeof(float));

        // Accumulate embeddings for all n-grams
        for (int end = 0; end < 16; end++) {
            for (int n = 1; n <= MAX_NGRAM && n <= end+1; n++) {
                uint32_t h = fnv1a_32(xi + end - n + 1, n) & (HASH_SIZE - 1);
                const float *e = emb + (size_t)h * EMB_DIM;
                for (int d = 0; d < EMB_DIM; d++) sum_emb[d] += e[d];
            }
        }

        // MLP forward
        for (int h = 0; h < HIDDEN; h++) {
            float acc = b1[h];
            for (int d = 0; d < EMB_DIM; d++) acc += sum_emb[d] * W1[(size_t)d * HIDDEN + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < HIDDEN; h++) acc += hidden[h] * W2[(size_t)h * C + c];
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```