```hypothesis
A feedforward network with position-specific character embeddings and a single ReLU hidden layer can capture n-gram statistics while generalizing via dense embeddings, beating Kneser-Ney's 0.5157 dev accuracy. If dev accuracy ≤ 0.5157, the model fails to improve over the n-gram baseline.
```

```python
"""Feedforward network with position-specific embeddings for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 12345), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed seed for reproducibility
SEED = 12345
# Hyperparameter grid for tuning split (last 20% of train.in)
GRID = [
    {"E": 4, "H": 64, "lr": 1e-3, "L2": 1e-4},
    {"E": 8, "H": 128, "lr": 3e-3, "L2": 1e-4},
    {"E": 16, "H": 256, "lr": 1e-3, "L2": 1e-5},
]
EPOCHS_TUNE = 30
EPOCHS_FULL = 100
BATCH = 64
SAMPLES = 600000  # max samples per epoch for epoch count


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_mapping(class_chars):
    """Map byte value -> class index (0..C-1), unknown -> C."""
    C = len(class_chars)
    mapping = np.full(256, C, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        mapping[ord(ch)] = idx
    return mapping


def encode_inputs(X_bytes, mapping):
    """Convert raw bytes (N, d) to class indices (N, d)."""
    return mapping[X_bytes]


def init_params(d, C, E, H, rng):
    # embeddings: (d, C, E)
    emb = (rng.uniform(-1, 1, (d, C, E)) * math.sqrt(6.0 / (C * E))).astype(np.float32)
    # W1: (d*E, H)
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: (H, C)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return emb, W1, b1, W2, b2


def forward(emb, W1, b1, W2, b2, X_idx):
    """X_idx: (N, d) int32. Returns logits (N, C), hidden (N, H) for backward."""
    N, d = X_idx.shape
    E = emb.shape[2]
    H = W1.shape[1]
    # Embedding lookup: (N, d, E)
    emb_vecs = emb[np.arange(d), X_idx.T].transpose(1, 0, 2)  # (N, d, E)
    # Flatten to (N, d*E)
    flat = emb_vecs.reshape(N, d * E)
    # Hidden layer
    hidden_pre = flat @ W1 + b1
    hidden = np.maximum(hidden_pre, 0, dtype=np.float32)
    # Output
    logits = hidden @ W2 + b2
    return logits, hidden, flat, hidden_pre


def loss_and_grad(logits, y, hidden, flat, hidden_pre, W2, emb, X_idx, L2):
    """Compute gradients for all parameters."""
    N, C = logits.shape
    d, C_emb, E = emb.shape
    H = W2.shape[0]

    # Softmax cross-entropy gradient
    logits_max = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - logits_max)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    probs /= N  # (N, C)

    # Output layer gradients
    grad_W2 = hidden.T @ probs + L2 * W2  # (H, C)
    grad_b2 = probs.sum(axis=0)           # (C,)

    # Hidden layer gradient
    grad_hidden = probs @ W2.T            # (N, H)
    grad_hidden[hidden_pre <= 0] = 0.0    # ReLU derivative

    # W1, b1 gradients
    grad_W1 = flat.T @ grad_hidden + L2 * W1  # (d*E, H)
    grad_b1 = grad_hidden.sum(axis=0)         # (H,)

    # Embedding gradients
    grad_flat = grad_hidden @ W1.T            # (N, d*E)
    grad_emb_vecs = grad_flat.reshape(N, d, E)  # (N, d, E)
    grad_emb = np.zeros_like(emb)
    # Accumulate gradients per (position, class)
    for j in range(d):
        idx_j = X_idx[:, j]  # (N,)
        for n in range(N):
            grad_emb[j, idx_j[n]] += grad_emb_vecs[n, j]
    # Add L2 on embeddings? Not typical, but we can add small L2.
    grad_emb += L2 * emb

    return grad_emb, grad_W1, grad_b1, grad_W2, grad_b2


def accuracy(logits, y):
    return np.mean(np.argmax(logits, axis=1) == y)


def train_model(X_idx, y, d, C, E, H, lr, L2, epochs, rng, X_val=None, y_val=None):
    """Train with Adam, return best parameters (by validation accuracy if provided)."""
    emb, W1, b1, W2, b2 = init_params(d, C, E, H, rng)
    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    N = X_idx.shape[0]
    steps_per_epoch = max(1, math.ceil(N / BATCH))
    max_steps = epochs * steps_per_epoch

    best_val_acc = -1.0
    best_params = None

    for step in range(max_steps):
        # Shuffle once per epoch
        if step % steps_per_epoch == 0:
            order = rng.permutation(N)
        batch_idx = order[(step % steps_per_epoch) * BATCH: (step % steps_per_epoch + 1) * BATCH]
        xb = X_idx[batch_idx]
        yb = y[batch_idx]

        logits, hidden, flat, hidden_pre = forward(emb, W1, b1, W2, b2, xb)
        grads = loss_and_grad(logits, yb, hidden, flat, hidden_pre, W2, emb, xb, L2)

        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m[i] = beta1 * m[i] + (1 - beta1) * gr
            v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
            m_hat = m[i] / (1 - beta1 ** t)
            v_hat = v[i] / (1 - beta2 ** t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

        # Validation check at epoch boundaries
        if X_val is not None and (step + 1) % steps_per_epoch == 0:
            val_logits, _, _, _ = forward(emb, W1, b1, W2, b2, X_val)
            val_acc = accuracy(val_logits, y_val)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_params = [p.copy() for p in params]

    if best_params is not None:
        return best_params
    return params


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    class_chars = card["class_chars"]
    mapping = build_mapping(class_chars)

    # Read data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_bytes = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    # Map target bytes to class indices
    y = mapping[y_bytes]

    # Convert inputs
    X_idx = encode_inputs(X_bytes, mapping)

    N = X_idx.shape[0]
    # Tuning split: last 20%
    split = int(0.8 * N)
    X_train, X_tune = X_idx[:split], X_idx[split:]
    y_train, y_tune = y[:split], y[split:]

    rng = np.random.default_rng(SEED)

    # Hyperparameter search on tuning split
    best_hp = None
    best_tune_acc = -1.0
    for hp in GRID:
        # Use same seed for each trial to ensure fair comparison
        trial_rng = np.random.default_rng(SEED)
        params = train_model(X_train, y_train, d, C, hp["E"], hp["H"], hp["lr"], hp["L2"],
                             EPOCHS_TUNE, trial_rng, X_tune, y_tune)
        # Evaluate on tuning split
        emb, W1, b1, W2, b2 = params
        logits, _, _, _ = forward(emb, W1, b1, W2, b2, X_tune)
        acc = accuracy(logits, y_tune)
        if acc > best_tune_acc:
            best_tune_acc = acc
            best_hp = hp

    # Retrain on full data with best hyperparameters
    final_rng = np.random.default_rng(SEED)
    final_params = train_model(X_idx, y, d, C, best_hp["E"], best_hp["H"],
                               best_hp["lr"], best_hp["L2"], EPOCHS_FULL, final_rng)

    emb, W1, b1, W2, b2 = final_params
    E, H = best_hp["E"], best_hp["H"]

    # Write weights.bin
    # Format: magic, d, E, H, C; mapping[256]; embeddings[d*C*E]; W1[d*E*H]; b1[H]; W2[H*C]; b2[C]
    magic = 0x464E4E31  # "FNN1"
    header = struct.pack("<5i", magic, d, E, H, C)
    mapping_bytes = mapping.astype(np.uint8).tobytes()
    # Ensure little-endian float32
    emb_bytes = emb.astype("<f4").tobytes()
    W1_bytes = W1.astype("<f4").tobytes()
    b1_bytes = b1.astype("<f4").tobytes()
    W2_bytes = W2.astype("<f4").tobytes()
    b2_bytes = b2.astype("<f4").tobytes()

    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(mapping_bytes)
        f.write(emb_bytes)
        f.write(W1_bytes)
        f.write(b1_bytes)
        f.write(W2_bytes)
        f.write(b2_bytes)


if __name__ == "__main__":
    main()
```

```c
/* Feedforward network with position-specific embeddings for next-character prediction.
 * ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index). */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }

    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }

    // Expected weight size
    long expected = 20 + 256 + (long)d * C * E * 4 + (long)d * E * H * 4 + H * 4 + (long)H * C * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    // Pointers into weight buffer
    unsigned char *p = wb + 20;
    uint8_t *map = (uint8_t *)p; p += 256;
    float *emb = (float *)p; p += (long)d * C * E * 4;
    float *W1 = (float *)p; p += (long)d * E * H * 4;
    float *b1 = (float *)p; p += H * 4;
    float *W2 = (float *)p; p += (long)H * C * 4;
    float *b2 = (float *)p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float *emb_concat = malloc(sizeof(float) * d * E);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup and concatenation
        for (int j = 0; j < d; j++) {
            uint8_t cls = map[xi[j]];
            if (cls >= C) cls = 0; // fallback, should not happen
            const float *e = emb + ((long)j * C + cls) * E;
            memcpy(emb_concat + j * E, e, E * sizeof(float));
        }

        // Hidden layer: ReLU(emb_concat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < d * E; f++) {
                sum += emb_concat[f] * W1[(long)f * H + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[(long)h * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(hidden); free(logits); free(emb_concat);
    free(wb); if (x) free(x);
    return 0;
}
```