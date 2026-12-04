```hypothesis
Family: label-ngram-embed (character n-gram embeddings with hashing). It learns distributed representations for character n-grams up to length 5, sums them to form a context vector, and predicts with a linear layer. This captures subword structure like FastText but for next-character prediction, and should outperform Kneser-Ney by generalizing across similar n-grams. Failure would be dev accuracy ≤ 0.5157 or inference cost > 2× label-linear.
```

```python
import json, math, struct, sys, os

import numpy as np

# Hyperparameters (chosen a priori, no tuning split used)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
D = 32                     # embedding dimension
MAX_NGRAM = 5              # maximum n-gram length
NUM_BUCKETS = 1 << 18      # 262144 hash buckets
MAGIC = 0x4E47524D         # 'NGRM'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fnv1a_32(buf):
    """FNV-1a 32-bit hash, returns unsigned 32-bit int."""
    h = 0x811c9dc5  # 2166136261
    for b in buf:
        h ^= b
        h = (h * 0x01000193) & 0xffffffff  # 16777619
    return h

def ngram_buckets(ctx, max_n=MAX_NGRAM, num_buckets=NUM_BUCKETS):
    """Return list of bucket indices for all n-grams (1..max_n) in ctx."""
    buckets = []
    L = len(ctx)
    for n in range(1, max_n + 1):
        for i in range(L - n + 1):
            h = fnv1a_32(ctx[i:i+n])
            buckets.append(h % num_buckets)
    return buckets

def main():
    card = json.load(open(sys.argv[1]))
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 16

    # Prepare data
    n = len(X_recs)
    # Precompute bucket lists for all examples
    bucket_lists = [ngram_buckets(rec) for rec in X_recs]
    y = np.array([r[0] for r in y_recs], dtype=np.int64)

    # Initialize parameters
    rng = np.random.default_rng(SEED)
    emb = (rng.uniform(-1, 1, (NUM_BUCKETS, D)) * math.sqrt(6.0 / D)).astype(np.float32)
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [emb, W, b]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Training loop
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            # Forward
            batch_size = len(idx)
            emb_sum = np.zeros((batch_size, D), np.float32)
            for i, ex_idx in enumerate(idx):
                buckets = bucket_lists[ex_idx]
                if buckets:
                    emb_sum[i] = emb[buckets].sum(axis=0)
            logits = emb_sum @ W + b
            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(batch_size), y[idx]] -= 1.0
            probs /= batch_size  # dL/dlogits
            # Gradients
            grad_W = emb_sum.T @ probs + L2 * W
            grad_b = probs.sum(axis=0)
            grad_emb = np.zeros_like(emb)
            for i, ex_idx in enumerate(idx):
                buckets = bucket_lists[ex_idx]
                if buckets:
                    np.add.at(grad_emb, buckets, probs[i:i+1])  # shape (1,D) broadcasts
            grad_emb += L2 * emb
            grads = [grad_emb, grad_W, grad_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Header: magic, num_buckets, D, C, max_ngram, input_bytes
    header = struct.pack("<6i", MAGIC, NUM_BUCKETS, D, C, MAX_NGRAM, d)
    # Embeddings (row-major), W (row-major), b
    out = header + emb.astype("<f4").tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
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

/* FNV-1a 32-bit hash */
static uint32_t fnv1a_32(const unsigned char *data, size_t len) {
    uint32_t h = 0x811c9dc5;
    for (size_t i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x01000193;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x4E47524D) { fprintf(stderr, "bad weights\n"); return 3; }
    int num_buckets = hd[1];
    int D = hd[2];
    int C = hd[3];
    int max_ngram = hd[4];
    int d = hd[5];
    if (C < 1 || C > 256 || D < 1 || num_buckets < 1 || d != 16 || max_ngram != 5) {
        fprintf(stderr, "bad weights params\n"); return 3;
    }
    size_t expected = 24 + (size_t)num_buckets * D * 4 + (size_t)D * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W = emb + (size_t)num_buckets * D;
    const float *b = W + (size_t)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = (float *)malloc(sizeof(float) * D);
    float *logits = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* zero emb_sum */
        for (int j = 0; j < D; j++) emb_sum[j] = 0.0f;

        /* accumulate n-gram embeddings */
        for (int n = 1; n <= max_ngram; n++) {
            for (int start = 0; start <= d - n; start++) {
                uint32_t h = fnv1a_32(xi + start, n);
                uint32_t bucket = h % (uint32_t)num_buckets;
                const float *e = emb + (size_t)bucket * D;
                for (int j = 0; j < D; j++) emb_sum[j] += e[j];
            }
        }

        /* logits = emb_sum @ W + b */
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < D; j++) sum += emb_sum[j] * W[(size_t)j * C + c];
            logits[c] = sum;
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_sum); free(logits);
    return 0;
}
```