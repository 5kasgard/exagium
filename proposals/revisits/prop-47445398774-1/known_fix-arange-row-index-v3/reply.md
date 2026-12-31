```hypothesis
We propose a position-wise embedding MLP (label-emb-mlp) with 8-dimensional embeddings per byte position and a 256-unit ReLU hidden layer. This captures positional n-gram statistics more effectively than linear models and is more parameter-efficient than Kneser-Ney for short contexts. If dev accuracy does not exceed 0.52, the approach fails.
```

```python
"""Position-wise embedding MLP for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: 16 positions × 256 bytes → 8-dim embeddings → concat (128) → ReLU(256) → 65 logits.
Adam lr=1e-3, L2=1e-5, batch=128, epochs=30.
Weights format: magic 0x454D424C, d, E, H, C; float32 arrays in order:
  emb[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
E = 8          # embedding dimension per position
H = 256        # hidden layer size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 128
EPOCHS = 30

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
    # Load data
    X_bytes = b"".join(records(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # embeddings: (d, 256, E)
    emb = rng.normal(0, 0.01, size=(d, 256, E)).astype(np.float32)
    # W1: (d*E, H)
    W1 = rng.normal(0, math.sqrt(2.0 / (d * E)), size=(d * E, H)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    # W2: (H, C)
    W2 = rng.normal(0, math.sqrt(2.0 / H), size=(H, C)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute one-hot indices for embedding lookup? We'll use advanced indexing.
    # For each position, we need to gather embeddings for the byte values.
    # We'll do it per batch.

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            # Embedding lookup: (B, d, E)
            emb_lookup = emb[np.arange(d), xb.T].transpose(1, 0, 2)  # (B, d, E)
            flat = emb_lookup.reshape(B, d * E)                      # (B, d*E)
            hidden = flat @ W1 + b1                                  # (B, H)
            hidden_relu = np.maximum(hidden, 0)
            logits = hidden_relu @ W2 + b2                           # (B, C)

            # Softmax cross-entropy
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradient of loss w.r.t logits
            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B

            # Backprop
            grad_W2 = hidden_relu.T @ grad_logits                    # (H, C)
            grad_b2 = grad_logits.sum(axis=0)                        # (C,)
            grad_hidden_relu = grad_logits @ W2.T                    # (B, H)
            grad_hidden = grad_hidden_relu * (hidden > 0)            # (B, H)
            grad_W1 = flat.T @ grad_hidden                           # (d*E, H)
            grad_b1 = grad_hidden.sum(axis=0)                        # (H,)
            grad_flat = grad_hidden @ W1.T                           # (B, d*E)
            grad_emb_lookup = grad_flat.reshape(B, d, E)             # (B, d, E)
            # Accumulate gradients for embeddings
            grad_emb = np.zeros_like(emb)
            for pos in range(d):
                bytes_pos = xb[:, pos]                               # (B,)
                np.add.at(grad_emb[pos], bytes_pos, grad_emb_lookup[:, pos, :])

            # L2 regularization gradients (only on weights, not biases/embeddings? We'll regularize all)
            grad_W1 += L2 * W1
            grad_W2 += L2 * W2
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    # Header: magic, d, E, H, C (5 int32)
    header = struct.pack("<5i", 0x454D424C, d, E, H, C)
    # Arrays in order: emb, W1, b1, W2, b2
    out_bytes = header
    out_bytes += emb.astype("<f4").tobytes()
    out_bytes += W1.astype("<f4").tobytes()
    out_bytes += b1.astype("<f4").tobytes()
    out_bytes += W2.astype("<f4").tobytes()
    out_bytes += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out_bytes)

if __name__ == "__main__":
    main()
```

```c
/* Position-wise embedding MLP inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte (class index). */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize hidden with bias
        for (int h = 0; h < H; h++) hidden[h] = b1[h];

        // Accumulate embeddings * W1
        for (int p = 0; p < d; p++) {
            unsigned char byte = xi[p];
            const float *e = emb + ((long)p * 256 + byte) * E;
            for (int ee = 0; ee < E; ee++) {
                float ev = e[ee];
                if (ev == 0.0f) continue;
                const float *w1_row = W1 + ((long)(p * E + ee) * H);
                for (int h = 0; h < H; h++) hidden[h] += ev * w1_row[h];
            }
        }

        // ReLU
        for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;

        // Output layer
        for (int c = 0; c < C; c++) scores[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            if (hv == 0.0f) continue;
            const float *w2_row = W2 + (long)h * C;
            for (int c = 0; c < C; c++) scores[c] += hv * w2_row[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```