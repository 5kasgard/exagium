```hypothesis
Family: label-hashngram (hashed n-gram linear model). Uses all suffixes (1..16 bytes) of the context as features, hashed to 4096 buckets, with a linear classifier trained by Adam. Captures variable-length dependencies like Kneser‑Ney but discriminatively. If dev accuracy < 0.50, the hashing collisions or linear model are insufficient.
```
```python
"""label-hashngram: hashed suffix n-gram linear model for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Features: all suffixes of the 16-byte context (lengths 1..16), each hashed to 4096 buckets (FNV-1a).
Model: multinomial logistic regression with L2 regularization, optimized by Adam.
Weights format: magic 0x484E474C, int32 d=16, B=4096, C=65; float32 bias[C]; float32 W[B][C] (row-major)."""
import json, struct, sys, math

import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 20
B = 4096          # number of hash buckets
MAGIC = 0x484E474C  # 'HNGL' in little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fnv1a_buckets(ctx, d, B):
    """Return list of B bucket indices for all suffixes of ctx (len d)."""
    buckets = []
    # suffixes: last 1 byte, last 2 bytes, ..., last d bytes
    for L in range(1, d + 1):
        start = d - L
        h = 2166136261
        for b in ctx[start:]:
            h ^= b
            h = (h * 16777619) & 0xFFFFFFFF
        buckets.append(h % B)
    return buckets

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    train_ctx = records(sys.argv[2])
    train_y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(train_ctx)
    assert all(len(c) == d for c in train_ctx)

    # Precompute bucket indices for all training examples
    bucket_idx = np.empty((n, d), dtype=np.int32)
    for i, ctx in enumerate(train_ctx):
        bucket_idx[i] = fnv1a_buckets(ctx, d, B)

    # Initialize weights and Adam state
    rng = np.random.default_rng(SEED)
    W = (rng.standard_normal((B, C), dtype=np.float32) * 0.01).astype(np.float32)
    bias = np.zeros(C, dtype=np.float32)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_b, v_b = np.zeros_like(bias), np.zeros_like(bias)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Training loop
    max_epochs = min(MAX_EPOCHS, math.ceil(600000 / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            buckets = bucket_idx[idx]          # (batch, d)
            y = train_y[idx]                   # (batch,)

            # Forward: scores = bias + sum_{buckets} W[bucket]
            scores = bias + np.sum(W[buckets], axis=1)   # (batch, C)
            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores, dtype=np.float32)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(y)), y] -= 1.0
            grad_scores = probs / len(y)       # (batch, C)

            # Gradients for bias and W
            g_bias = grad_scores.sum(axis=0)   # (C,)
            g_W = np.zeros_like(W)
            np.add.at(g_W, buckets.ravel(), np.repeat(grad_scores, d, axis=0))
            g_W += L2 * W
            g_bias += L2 * bias

            # Adam update
            t += 1
            for param, grad, m, v in [(W, g_W, m_W, v_W), (bias, g_bias, m_b, v_b)]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    out = struct.pack("<4i", MAGIC, d, B, C)
    out += bias.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-hashngram inference: ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte (class index).
 * Weights format: magic 0x484E474C, int32 d, B, C; float32 bias[C]; float32 W[B][C] (row-major). */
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
    uint32_t h = 2166136261u;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 16777619u;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x484E474C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], B = hd[2], C = hd[3];
    if (d != 16 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * C + 4L * (long)B * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *W = bias + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize scores with bias
        for (int c = 0; c < C; c++) scores[c] = bias[c];

        // Add weights for each suffix (lengths 1..d)
        for (int L = 1; L <= d; L++) {
            int start = d - L;
            uint32_t bucket = fnv1a(xi + start, L) % B;
            const float *w_row = W + (long)bucket * C;
            for (int c = 0; c < C; c++) scores[c] += w_row[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```