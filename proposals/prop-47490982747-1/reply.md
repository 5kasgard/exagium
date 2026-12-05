```hypothesis
The "label-hashnet" family uses feature hashing of all character n-grams (lengths 1–4) from the 16-byte context into a fixed embedding table, followed by a two-layer ReLU MLP. This captures variable-order subword patterns and non-linear interactions more effectively than fixed-context linear models or pure n-gram counting, while staying computationally lightweight. It should surpass Kneser-Ney (0.5157) by learning distributed n-gram representations. If dev accuracy does not exceed 0.52, the hypothesis is disproven.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
B = 4096       # hash buckets
D = 32         # embedding dim
H = 64         # hidden units
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 128
EPOCHS = 20
P = 131        # hash prime
NGRAM_MAX = 4  # max n-gram length

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def hash_ngram(ngram):
    h = 0
    for b in ngram:
        h = (h * P + (b + 1)) % B
    return h

def compute_buckets(contexts):
    """contexts: (N, 16) uint8 -> (N, 58) int32 bucket indices"""
    N = contexts.shape[0]
    # number of n-grams: sum_{L=1..4} (16-L+1) = 16+15+14+13 = 58
    buckets = np.zeros((N, 58), dtype=np.int32)
    idx = 0
    for L in range(1, NGRAM_MAX + 1):
        for start in range(0, 17 - L):
            ngrams = contexts[:, start:start+L]  # (N, L)
            # vectorized hash
            h = np.zeros(N, dtype=np.int64)
            for pos in range(L):
                h = (h * P + (ngrams[:, pos].astype(np.int64) + 1)) % B
            buckets[:, idx] = h.astype(np.int32)
            idx += 1
    return buckets

def softmax_cross_entropy(logits, y):
    # logits: (batch, C), y: (batch,)
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    batch = logits.shape[0]
    loss = -np.log(probs[np.arange(batch), y] + 1e-12).mean()
    grad = probs
    grad[np.arange(batch), y] -= 1.0
    grad /= batch
    return loss, grad

def relu(x):
    return np.maximum(x, 0)

def relu_grad(x):
    return (x > 0).astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    ctx_recs = records(sys.argv[2])
    tgt_recs = records(sys.argv[3])
    X = np.frombuffer(b"".join(ctx_recs), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in tgt_recs], dtype=np.int64)
    C = card["classes"]
    N = X.shape[0]

    # Precompute n-gram buckets for all examples
    buckets = compute_buckets(X)  # (N, 58)

    rng = np.random.default_rng(SEED)
    # Initialize parameters
    emb = (rng.normal(0, 0.01, (B, D))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / D), (D, H))).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    order = np.arange(N)
    for epoch in range(EPOCHS):
        rng.shuffle(order)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            batch_buckets = buckets[idx]      # (batch, 58)
            batch_y = y[idx]

            # Forward
            # Sum embeddings for each example
            # emb[batch_buckets] -> (batch, 58, D)
            x = np.sum(emb[batch_buckets], axis=1)  # (batch, D)
            h_pre = x @ W1 + b1
            h = relu(h_pre)
            logits = h @ W2 + b2

            loss, grad_logits = softmax_cross_entropy(logits, batch_y)

            # Backward
            grad_W2 = h.T @ grad_logits
            grad_b2 = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W2.T
            grad_h_pre = grad_h * relu_grad(h_pre)
            grad_W1 = x.T @ grad_h_pre
            grad_b1 = grad_h_pre.sum(axis=0)
            grad_x = grad_h_pre @ W1.T

            # Gradient for embeddings: each example's grad_x is added to its 58 buckets
            grad_emb = np.zeros_like(emb)
            # We can scatter-add using a loop over the 58 positions (fast enough)
            for pos in range(58):
                b_idx = batch_buckets[:, pos]  # (batch,)
                np.add.at(grad_emb, b_idx, grad_x)

            # Add L2 regularization
            grad_emb += L2 * emb
            grad_W1 += L2 * W1
            grad_W2 += L2 * W2

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights file
    # Magic: 0x48415348 ("HASH")
    # Format: int32 magic, B, D, H, C; then float32 arrays in order:
    # emb [B, D], W1 [D, H], b1 [H], W2 [H, C], b2 [C]
    out = struct.pack("<5i", 0x48415348, B, D, H, C)
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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

#define MAX_NGRAMS 58
#define MAX_NGRAM_LEN 4
#define P 131

static inline uint32_t hash_ngram(const unsigned char *ngram, int len, uint32_t B) {
    uint32_t h = 0;
    for (int i = 0; i < len; i++) {
        h = (h * P + (ngram[i] + 1)) % B;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x48415348) { fprintf(stderr, "bad weights\n"); return 3; }
    int B = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (B <= 0 || D <= 0 || H <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }

    // Expected size: 5*4 + B*D*4 + D*H*4 + H*4 + H*C*4 + C*4
    long expected = 20L
        + 4L * B * D
        + 4L * D * H
        + 4L * H
        + 4L * H * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)B * D;
    const float *b1 = W1 + (long)D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float *x_vec = (float *)malloc(D * sizeof(float));
    float *h_vec = (float *)malloc(H * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));
    uint32_t buckets[MAX_NGRAMS];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // Compute all n-gram hashes (lengths 1..4)
        int bidx = 0;
        for (int L = 1; L <= MAX_NGRAM_LEN; L++) {
            for (int start = 0; start <= 16 - L; start++) {
                buckets[bidx++] = hash_ngram(xi + start, L, B);
            }
        }

        // Sum embeddings
        memset(x_vec, 0, D * sizeof(float));
        for (int b = 0; b < MAX_NGRAMS; b++) {
            const float *e = emb + (long)buckets[b] * D;
            for (int d = 0; d < D; d++) x_vec[d] += e[d];
        }

        // Hidden layer: h = relu(x_vec @ W1 + b1)
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int d = 0; d < D; d++) sum += x_vec[d] * W1[(long)d * H + u];
            h_vec[u] = sum > 0.0f ? sum : 0.0f;
        }

        // Output logits: logits = h_vec @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h_vec[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;

        put_rec(stdout, &best, 1);
    }

    free(x_vec); free(h_vec); free(logits);
    return 0;
}
```