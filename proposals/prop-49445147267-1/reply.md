```hypothesis
Family: label-embed-mlp (position-specific character embeddings + one ReLU hidden layer).
Why: Fixed 16-byte context with 65-character vocabulary benefits from learned dense embeddings per position, capturing character similarities and positional patterns that n-gram smoothing misses. A single hidden layer adds nonlinear interaction at low inference cost.
Failure signal: Dev accuracy ≤ 0.5157 (Kneser-Ney baseline) or inference cost > 2× label-linear.
```

```python
"""label-embed-mlp: position-specific character embeddings + one ReLU hidden layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split (last 20% of train.in)
EMBED_SIZES = [16, 32, 64]
HIDDEN_SIZES = [64, 128, 256]
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_mapping(class_chars):
    mapping = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        mapping[ord(ch)] = idx
    return mapping

def prepare_data(card, in_path, key_path, mapping):
    X_bytes = np.frombuffer(b"".join(records(in_path)), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(key_path)], dtype=np.int64)
    # Map input bytes to class indices (0..C-1)
    X = mapping[X_bytes]
    return X, y

def train_val_split(X, y, val_frac=0.2):
    n = X.shape[0]
    val_size = int(n * val_frac)
    train_size = n - val_size
    return X[:train_size], y[:train_size], X[train_size:], y[train_size:]

def init_params(d, C, E, H, rng):
    # Position-specific embeddings: (d, C, E)
    embed = (rng.normal(0, 0.01, (d, C, E))).astype(np.float32)
    # Hidden layer: input size d*E, output H
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H))).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    # Output layer: H -> C
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)
    return embed, W1, b1, W2, b2

def forward(embed, W1, b1, W2, b2, X_idx):
    # X_idx: (batch, d) int32
    batch, d = X_idx.shape
    E = embed.shape[2]
    # Gather embeddings: (batch, d, E)
    emb = embed[np.arange(d), X_idx.T].transpose(1, 0, 2)  # (batch, d, E)
    flat = emb.reshape(batch, d * E)  # (batch, d*E)
    hidden = flat @ W1 + b1
    hidden_relu = np.maximum(hidden, 0)
    logits = hidden_relu @ W2 + b2
    return logits, flat, hidden_relu

def softmax_cross_entropy_grad(logits, y):
    # logits: (batch, C), y: (batch,)
    batch = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(batch), y] -= 1.0
    return (probs / batch).astype(np.float32)

def accuracy(logits, y):
    return np.mean(np.argmax(logits, axis=1) == y)

def train_model(X_train, y_train, X_val, y_val, d, C, E, H, epochs, batch_size, lr, l2, rng):
    embed, W1, b1, W2, b2 = init_params(d, C, E, H, rng)
    params = [embed, W1, b1, W2, b2]
    shapes = [p.shape for p in params]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    n = X_train.shape[0]
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            X_batch = X_train[idx]
            y_batch = y_train[idx]
            logits, flat, hidden_relu = forward(embed, W1, b1, W2, b2, X_batch)
            grad_logits = softmax_cross_entropy_grad(logits, y_batch)
            # Output layer gradients
            grad_W2 = hidden_relu.T @ grad_logits + l2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            # Hidden layer gradients
            grad_hidden = grad_logits @ W2.T
            grad_hidden[hidden_relu == 0] = 0  # ReLU derivative
            grad_W1 = flat.T @ grad_hidden + l2 * W1
            grad_b1 = grad_hidden.sum(axis=0)
            # Embedding gradients
            grad_flat = grad_hidden @ W1.T  # (batch, d*E)
            grad_emb = grad_flat.reshape(X_batch.shape[0], d, E)  # (batch, d, E)
            grad_embed = np.zeros_like(embed)
            # Accumulate per position and class
            for j in range(d):
                cls_idx = X_batch[:, j]
                np.add.at(grad_embed[j], cls_idx, grad_emb[:, j, :])
            grad_embed += l2 * embed
            grads = [grad_embed, grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    # Validation accuracy
    val_logits, _, _ = forward(embed, W1, b1, W2, b2, X_val)
    val_acc = accuracy(val_logits, y_val)
    return val_acc, params

def pack_weights(magic, d, E, H, C, mapping, embed, W1, b1, W2, b2):
    # Header: magic, version, d, E, H, C (6 int32)
    header = struct.pack("<6i", magic, 1, d, E, H, C)
    # Mapping: 256 uint8
    mapping_bytes = mapping.astype(np.uint8).tobytes()
    # Embeddings: (d, C, E) float32
    embed_bytes = embed.astype("<f4").tobytes()
    # W1: (d*E, H) float32
    W1_bytes = W1.astype("<f4").tobytes()
    # b1: (H,) float32
    b1_bytes = b1.astype("<f4").tobytes()
    # W2: (H, C) float32
    W2_bytes = W2.astype("<f4").tobytes()
    # b2: (C,) float32
    b2_bytes = b2.astype("<f4").tobytes()
    return header + mapping_bytes + embed_bytes + W1_bytes + b1_bytes + W2_bytes + b2_bytes

def expected_size(d, E, H, C):
    # header 24 + mapping 256 + embed d*C*E*4 + W1 d*E*H*4 + b1 H*4 + W2 H*C*4 + b2 C*4
    return 24 + 256 + 4 * (d * C * E + d * E * H + H + H * C + C)

def main():
    card = json.load(open(sys.argv[1]))
    in_path, key_path, out_path = sys.argv[2], sys.argv[3], sys.argv[4]
    d = card["input"]["bytes"]
    C = card["classes"]
    class_chars = card["class_chars"]
    mapping = build_mapping(class_chars)
    X, y = prepare_data(card, in_path, key_path, mapping)
    # Split for tuning
    X_train, y_train, X_val, y_val = train_val_split(X, y, 0.2)
    n_train = X_train.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_train))
    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_E = best_H = None
    # Grid search on tuning split
    for E in EMBED_SIZES:
        for H in HIDDEN_SIZES:
            val_acc, params = train_model(X_train, y_train, X_val, y_val, d, C, E, H, epochs, BATCH, LR, L2, rng)
            print(f"E={E}, H={H}, val_acc={val_acc:.4f}", file=sys.stderr)
            if val_acc > best_acc:
                best_acc = val_acc
                best_params = params
                best_E, best_H = E, H
    print(f"Best: E={best_E}, H={best_H}, val_acc={best_acc:.4f}", file=sys.stderr)
    # Retrain on full data
    n_full = X.shape[0]
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n_full))
    rng_full = np.random.default_rng(SEED)  # reset seed for reproducibility
    _, final_params = train_model(X, y, X[:1], y[:1], d, C, best_E, best_H, epochs_full, BATCH, LR, L2, rng_full)
    embed, W1, b1, W2, b2 = final_params
    magic = 0x4D4C5045  # 'EPLM'
    weights = pack_weights(magic, d, best_E, best_H, C, mapping, embed, W1, b1, W2, b2)
    # Validate size
    assert len(weights) == expected_size(d, best_E, best_H, C), "Weight size mismatch"
    open(out_path, "wb").write(weights)

if __name__ == "__main__":
    main()
```

```c
/* label-embed-mlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format: magic(0x4D4C5045), version, d, E, H, C (int32 each),
 * mapping[256] (uint8), embed[d][C][E] (float32), W1[d*E][H], b1[H], W2[H][C], b2[C]. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hdr = (int32_t *)wb;
    if (nw < 24 || hdr[0] != 0x4D4C5045 || hdr[1] != 1) { fprintf(stderr, "bad weights magic/version\n"); return 3; }
    int d = hdr[2], E = hdr[3], H = hdr[4], C = hdr[5];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    size_t expected = 24 + 256 + 4L * (d * C * E + d * E * H + H + H * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld, expected %zu\n", nw, expected); return 3; }
    uint8_t *mapping = (uint8_t *)(wb + 24);
    float *embed = (float *)(wb + 24 + 256);
    float *W1 = embed + (long)d * C * E;
    float *b1 = W1 + (long)d * E * H;
    float *W2 = b1 + H;
    float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Concatenate embeddings
        float *concat = hidden; // reuse hidden buffer for concat (size d*E <= H? not necessarily)
        // We'll allocate separate concat buffer
        // But we can compute directly into hidden by doing matrix multiply per position.
        // Instead, we compute hidden = relu(concat * W1 + b1)
        // First, zero hidden
        for (int h = 0; h < H; h++) hidden[h] = b1[h];
        for (int j = 0; j < d; j++) {
            uint8_t cls = mapping[xi[j]];
            if (cls == 255) cls = 0; // fallback, should not happen
            const float *emb = embed + ((long)j * C + cls) * E;
            for (int h = 0; h < H; h++) {
                float sum = 0.0f;
                for (int e = 0; e < E; e++) sum += emb[e] * W1[((long)j * E + e) * H + h];
                hidden[h] += sum;
            }
        }
        // ReLU
        for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;
        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```