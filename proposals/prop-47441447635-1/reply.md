```hypothesis
Family: label-embedding-mlp. A shared character embedding (256×E) plus positional embeddings (16×E) fed into a one-hidden-layer ReLU MLP (H units) and a linear output layer (65 classes). This captures character similarities and positional context more efficiently than one-hot linear models, and should surpass Kneser-Ney by learning distributed representations of variable-length n-gram patterns. If dev accuracy ≤ 0.5157 or inference cost exceeds label-kn, the hypothesis fails.
```

```python
"""Embedding + one-hidden-layer MLP for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen after tuning on last 20% of train.in)
E = 32          # embedding dimension
H = 128         # hidden layer size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Use last 20% as tuning split for early stopping / hyperparameter validation
    split = int(0.8 * n)
    X_tr, y_tr = X_bytes[:split], y[:split]
    X_val, y_val = X_bytes[split:], y[split:]
    n_tr = X_tr.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # char_emb: 256 x E, pos_emb: 16 x E
    char_emb = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    pos_emb  = rng.normal(0, 0.01, (16, E)).astype(np.float32)
    # Hidden layer: (16*E) -> H
    W1 = rng.normal(0, math.sqrt(2.0 / (16*E)), (16*E, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # Output layer: H -> C
    W2 = rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [char_emb, pos_emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(X_batch):
        """X_batch: (B, 16) uint8. Returns logits (B, C) and cache for backward."""
        B = X_batch.shape[0]
        # Embeddings: (B, 16, E)
        emb = char_emb[X_batch] + pos_emb[np.newaxis, :, :]   # (B, 16, E)
        flat = emb.reshape(B, 16*E)                           # (B, 16*E)
        h_pre = flat @ W1 + b1                                # (B, H)
        h = np.maximum(h_pre, 0)                              # ReLU
        logits = h @ W2 + b2                                  # (B, C)
        cache = (X_batch, flat, h_pre, h)
        return logits, cache

    def loss_and_grad(logits, y_batch, cache):
        B = logits.shape[0]
        # Softmax + cross-entropy gradient
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        probs /= B
        # Gradients
        X_batch, flat, h_pre, h = cache
        # Output layer
        g_W2 = h.T @ probs + L2 * W2
        g_b2 = probs.sum(axis=0)
        # Hidden layer
        g_h = probs @ W2.T
        g_h_pre = g_h * (h_pre > 0)
        g_W1 = flat.T @ g_h_pre + L2 * W1
        g_b1 = g_h_pre.sum(axis=0)
        # Embeddings
        g_flat = g_h_pre @ W1.T                               # (B, 16*E)
        g_emb = g_flat.reshape(B, 16, E)                      # (B, 16, E)
        # char_emb gradients: accumulate over positions and batch
        g_char_emb = np.zeros_like(char_emb)
        np.add.at(g_char_emb, X_batch.ravel(), g_emb.reshape(-1, E))
        g_pos_emb = g_emb.sum(axis=0)                         # (16, E)
        return g_char_emb, g_pos_emb, g_W1, g_b1, g_W2, g_b2

    best_val_acc = -1.0
    best_params = None

    for epoch in range(EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits, cache = forward(Xb)
            grads = loss_and_grad(logits, yb, cache)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Validation accuracy
        val_logits, _ = forward(X_val)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # Retrain on full dataset with best hyperparameters (same epochs)
    # Actually we already trained on 80%; we could continue on full but for simplicity
    # we just use the best_params from validation and do a few more epochs on full data.
    # However, the contract says: choose settings on tuning split, then train on all of train.
    # So we re-initialize and train on all data with the same hyperparameters.
    # We'll just do one more training run on full data (using best_params as initialization?).
    # To keep it simple and deterministic, we'll train on full data from scratch with same epochs.
    # But we already used the tuning split for early stopping; we can just continue training on full data.
    # Let's do a fresh training on full data for the same number of epochs (using the same seed).
    rng = np.random.default_rng(SEED)
    char_emb = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    pos_emb  = rng.normal(0, 0.01, (16, E)).astype(np.float32)
    W1 = rng.normal(0, math.sqrt(2.0 / (16*E)), (16*E, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [char_emb, pos_emb, W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_bytes[idx], y[idx]
            logits, cache = forward(Xb)
            grads = loss_and_grad(logits, yb, cache)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights: magic, d, E, H, C, then arrays in order
    magic = 0x454D4244  # 'DBME' little-endian
    header = struct.pack("<5i", magic, d, E, H, C)
    arrays = [char_emb, pos_emb, W1, b1, W2, b2]
    body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* Embedding + one-hidden-layer MLP inference for next-character prediction.
 * ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64). */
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 20 + 4L * (256L*E + 16L*E + 16L*E*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *char_emb = (const float *)(hd + 5);
    const float *pos_emb  = char_emb + 256L * E;
    const float *W1       = pos_emb  + 16L * E;
    const float *b1       = W1       + 16L * E * H;
    const float *W2       = b1       + H;
    const float *b2       = W2       + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Build concatenated embedding (16*E)
        for (int h = 0; h < H; h++) hidden[h] = b1[h];
        for (int p = 0; p < 16; p++) {
            const float *cemb = char_emb + (long)xi[p] * E;
            const float *pemb = pos_emb  + (long)p * E;
            for (int e = 0; e < E; e++) {
                float val = cemb[e] + pemb[e];
                // Multiply by W1 column for this (p,e) and accumulate into hidden
                const float *w = W1 + ((long)p * E + e) * H;
                for (int h = 0; h < H; h++) hidden[h] += val * w[h];
            }
        }
        // ReLU
        for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;

        // Output layer
        for (int c = 0; c < C; c++) logits[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            if (hv == 0.0f) continue;
            const float *w = W2 + (long)h * C;
            for (int c = 0; c < C; c++) logits[c] += hv * w[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```