```hypothesis
Family: label-embmlp (shared embedding MLP). Uses a single 256×E embedding matrix shared across all 16 context positions, followed by one ReLU hidden layer of size H and a linear output layer. This reduces parameters vs. position‑specific one‑hot encodings (label‑linear) and lets the model generalize character similarities across positions, which is crucial for character‑level language modeling. The hidden layer captures non‑linear interactions between positions. Expect to beat label‑kn (0.5157) because embeddings + hidden layer can model longer‑range dependencies and smooth rare n‑grams. If dev accuracy ≤ 0.51, the approach fails to improve over Kneser‑Ney.
```

```python
"""label-embmlp: shared embedding MLP for next‑character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys
import numpy as np

# Fixed seed for reproducibility
SEED = 1
# Training hyperparameters (will be tuned on the last 20% of train.in)
BATCH = 64
LR = 3e-3
L2 = 1e-4
MAX_EPOCHS = 50
SAMPLES_PER_EPOCH = 600000  # approx, to limit epochs

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def relu(x):
    return np.maximum(x, 0, dtype=np.float32)

def relu_grad(x):
    return (x > 0).astype(np.float32)

def softmax_cross_entropy_grad(logits, targets):
    """logits: (B, C), targets: (B,) int. Returns gradient wrt logits (B, C)."""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits, dtype=np.float32)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(B), targets] -= 1.0
    return probs / B

def evaluate(X, y, emb, W1, b1, W2, b2):
    """Return accuracy on given data."""
    n = X.shape[0]
    correct = 0
    for i in range(0, n, BATCH):
        Xb = X[i:i+BATCH]
        yb = y[i:i+BATCH]
        # embeddings: (B, 16, E)
        emb_seq = emb[Xb]                       # (B, 16, E)
        flat = emb_seq.reshape(len(Xb), -1)     # (B, 16*E)
        h_pre = flat @ W1 + b1
        h = relu(h_pre)
        logits = h @ W2 + b2
        pred = logits.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n

def train_on_split(X_tr, y_tr, X_val, y_val, E, H, epochs, rng):
    """Train model on X_tr/y_tr, validate on X_val/y_val. Returns (emb, W1, b1, W2, b2, best_val_acc)."""
    C = 65
    d = 16
    # Initialize parameters
    emb = rng.normal(0, 0.1, (256, E)).astype(np.float32)
    W1 = rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    n_tr = X_tr.shape[0]
    best_val_acc = -1.0
    best_params = None

    for epoch in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            Xb = X_tr[idx]
            yb = y_tr[idx]
            B = len(Xb)

            # Forward
            emb_seq = emb[Xb]                       # (B, 16, E)
            flat = emb_seq.reshape(B, -1)           # (B, 16*E)
            h_pre = flat @ W1 + b1
            h = relu(h_pre)
            logits = h @ W2 + b2

            # Loss gradient
            g_logits = softmax_cross_entropy_grad(logits, yb)

            # Backprop
            g_W2 = h.T @ g_logits
            g_b2 = g_logits.sum(axis=0)

            g_h = g_logits @ W2.T
            g_h_pre = g_h * relu_grad(h_pre)

            g_W1 = flat.T @ g_h_pre
            g_b1 = g_h_pre.sum(axis=0)

            g_flat = g_h_pre @ W1.T                 # (B, 16*E)
            g_emb_seq = g_flat.reshape(B, 16, E)    # (B, 16, E)

            # Accumulate embedding gradients
            g_emb = np.zeros_like(emb)
            for j in range(16):
                np.add.at(g_emb, Xb[:, j], g_emb_seq[:, j, :])

            grads = [g_emb, g_W1, g_b1, g_W2, g_b2]

            # L2 regularization on weights (not biases or embeddings)
            grads[1] += L2 * W1
            grads[3] += L2 * W2

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Validation
        val_acc = evaluate(X_val, y_val, emb, W1, b1, W2, b2)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # Restore best
    if best_params is not None:
        emb, W1, b1, W2, b2 = best_params
    return emb, W1, b1, W2, b2, best_val_acc

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16 and C == 65

    # Load all training data
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Split: last 20% for tuning (validation), first 80% for training
    n = len(X_all)
    split = int(0.8 * n)
    X_tr, y_tr = X_all[:split], y_all[:split]
    X_val, y_val = X_all[split:], y_all[split:]

    rng = np.random.default_rng(SEED)

    # Hyperparameter grid (small, chosen on tuning split)
    grid = [
        (8, 64),
        (16, 128),
        (32, 256),
    ]
    best_E, best_H = 16, 128
    best_val = -1.0

    for E, H in grid:
        print(f"Trying E={E}, H={H}...", file=sys.stderr)
        _, _, _, _, _, val_acc = train_on_split(X_tr, y_tr, X_val, y_val, E, H, epochs=20, rng=rng)
        print(f"  val acc = {val_acc:.4f}", file=sys.stderr)
        if val_acc > best_val:
            best_val = val_acc
            best_E, best_H = E, H

    print(f"Best: E={best_E}, H={best_H}, val acc={best_val:.4f}", file=sys.stderr)

    # Retrain on full data with best hyperparameters
    emb, W1, b1, W2, b2, _ = train_on_split(X_all, y_all, X_val, y_val, best_E, best_H, epochs=MAX_EPOCHS, rng=rng)

    # Save weights
    # Format: magic, d, E, H, C; then embeddings[256][E], W1[d*E][H], b1[H], W2[H][C], b2[C] (all float32 little-endian)
    magic = 0x454D4231  # "EMB1"
    header = struct.pack("<5i", magic, d, best_E, best_H, C)
    out = bytearray()
    out += header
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
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format: magic 0x454D4231, int32 d, E, H, C; then float32 arrays:
 *   emb[256][E], W1[d*E][H], b1[H], W2[H][C], b2[C] (row-major). */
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
    if (nw < 20 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }

    // Expected file size
    long expected = 20 +
        4L * 256 * E +
        4L * d * E * H +
        4L * H +
        4L * H * C +
        4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float *flat = (float *)malloc(sizeof(float) * d * E);
    float *hidden = (float *)malloc(sizeof(float) * H);
    float *output = (float *)malloc(sizeof(float) * C);
    if (!flat || !hidden || !output) { fprintf(stderr, "malloc failed\n"); return 3; }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * E;
            memcpy(flat + j * E, e, E * sizeof(float));
        }

        // Hidden layer: hidden = ReLU(flat * W1 + b1)
        for (int h = 0; h < H; h++) hidden[h] = b1[h];
        for (int idx = 0; idx < d * E; idx++) {
            float f = flat[idx];
            if (f == 0.0f) continue;
            const float *w = W1 + (long)idx * H;
            for (int h = 0; h < H; h++) hidden[h] += f * w[h];
        }
        for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;

        // Output layer: output = hidden * W2 + b2
        for (int c = 0; c < C; c++) output[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            if (hv == 0.0f) continue;
            const float *w = W2 + (long)h * C;
            for (int c = 0; c < C; c++) output[c] += hv * w[c];
        }

        // Argmax
        unsigned char best = 0;
        float best_val = output[0];
        for (int c = 1; c < C; c++) {
            if (output[c] > best_val) { best_val = output[c]; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```