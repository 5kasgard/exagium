```hypothesis
We propose "label-emb": a shallow neural network that learns a per-column embedding for all 14 byte features (treating ordinal and categorical uniformly), concatenates them, and passes them through one ReLU hidden layer to a 2-class output. This reduces input dimensionality vs. one-hot encoding, allowing a larger hidden layer for similar parameter count, and can capture non-linear feature interactions. On Adult, where categorical features have high cardinality and ordinal features may have non-monotonic effects, embeddings should generalize better than label-linear (0.8524) and label-mlp16 (0.8591). If dev accuracy does not exceed 0.8591 at comparable or lower inference cost, the approach fails.
```

```python
"""label-emb: per-column embeddings + one ReLU hidden layer for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy + stdlib only."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid searched on the tuning split (last 20% of train.in)
CONFIGS = [
    {"E": 4, "H": 32, "lr": 3e-3, "epochs": 30, "batch": 64, "L2": 1e-4},
    {"E": 8, "H": 64, "lr": 3e-3, "epochs": 30, "batch": 64, "L2": 1e-4},
    {"E": 16, "H": 128, "lr": 1e-3, "epochs": 20, "batch": 64, "L2": 1e-4},
]
SEED = 1
SAMPLES_PER_EPOCH = 600000  # not used directly; we use epochs


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(d, E, H, C, rng):
    # embeddings: (d, 256, E)
    emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)
    # W1: (d*E, H), b1: (H,)
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: (H, C), b2: (C,)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return {"emb": emb, "W1": W1, "b1": b1, "W2": W2, "b2": b2}


def forward(X, params, training=True):
    """X: (n, d) uint8. Returns logits (n, C), and cache for backward if training."""
    d, E = params["emb"].shape[0], params["emb"].shape[2]
    n = X.shape[0]
    # Embedding lookup: (n, d, E)
    emb_seq = params["emb"][:, X]          # (d, n, E)
    emb_seq = np.transpose(emb_seq, (1, 0, 2))  # (n, d, E)
    flat = emb_seq.reshape(n, d * E)       # (n, d*E)
    # Hidden layer
    h_pre = flat @ params["W1"] + params["b1"]  # (n, H)
    h = np.maximum(h_pre, 0)               # ReLU
    # Output
    logits = h @ params["W2"] + params["b2"]    # (n, C)
    if training:
        cache = (flat, h_pre, h)
        return logits, cache
    return logits, None


def backward(X, y, cache, params, L2):
    flat, h_pre, h = cache
    n = X.shape[0]
    C = params["b2"].shape[0]
    # Softmax + cross-entropy gradient
    logits = h @ params["W2"] + params["b2"]
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    grad_logits = probs / n  # (n, C)
    # Output layer gradients
    grad_W2 = h.T @ grad_logits + L2 * params["W2"]
    grad_b2 = grad_logits.sum(axis=0)
    # Hidden layer gradients
    grad_h = grad_logits @ params["W2"].T  # (n, H)
    grad_h_pre = grad_h * (h_pre > 0)      # ReLU derivative
    # Input (flat) gradients
    grad_W1 = flat.T @ grad_h_pre + L2 * params["W1"]
    grad_b1 = grad_h_pre.sum(axis=0)
    # Embedding gradients: need to accumulate per (col, value)
    d, E = params["emb"].shape[0], params["emb"].shape[2]
    grad_emb = np.zeros_like(params["emb"])
    # grad_flat is (n, d*E) -> reshape to (n, d, E)
    grad_flat = grad_h_pre @ params["W1"].T
    grad_emb_seq = grad_flat.reshape(n, d, E)  # (n, d, E)
    # Accumulate over examples: for each column j, for each example i, value v = X[i,j], add grad_emb_seq[i,j] to grad_emb[j,v]
    for j in range(d):
        vals = X[:, j]  # (n,)
        np.add.at(grad_emb[j], vals, grad_emb_seq[:, j])
    grad_emb += L2 * params["emb"]
    return {"emb": grad_emb, "W1": grad_W1, "b1": grad_b1, "W2": grad_W2, "b2": grad_b2}


def adam_step(params, grads, state, t, lr):
    for key in params:
        m, v = state[key]
        g = grads[key]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        params[key] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)


def accuracy(X, y, params):
    logits, _ = forward(X, params, training=False)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def train_config(X_train, y_train, X_val, y_val, config, rng):
    d = X_train.shape[1]
    C = 2
    E, H = config["E"], config["H"]
    lr, epochs, batch, L2 = config["lr"], config["epochs"], config["batch"], config["L2"]
    params = init_params(d, E, H, C, rng)
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    n = X_train.shape[0]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            Xb, yb = X_train[idx], y_train[idx]
            logits, cache = forward(Xb, params, training=True)
            grads = backward(Xb, yb, cache, params, L2)
            t += 1
            adam_step(params, grads, state, t, lr)
    val_acc = accuracy(X_val, y_val, params)
    return val_acc, params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    # Split: last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_config = None
    for config in CONFIGS:
        # Use a derived seed for each config to keep deterministic
        config_rng = np.random.default_rng(SEED + hash(str(config)) % 2**32)
        val_acc, params = train_config(X_train, y_train, X_val, y_val, config, config_rng)
        if val_acc > best_acc:
            best_acc = val_acc
            best_params = params
            best_config = config
    print(f"Best config: {best_config}, val_acc: {best_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best config
    full_rng = np.random.default_rng(SEED + 12345)
    _, final_params = train_config(X, y, X_val, y_val, best_config, full_rng)  # X_val,y_val unused but func expects them

    # Save weights
    E, H = best_config["E"], best_config["H"]
    emb = final_params["emb"]   # (d, 256, E)
    W1 = final_params["W1"]     # (d*E, H)
    b1 = final_params["b1"]     # (H,)
    W2 = final_params["W2"]     # (H, C)
    b2 = final_params["b2"]     # (C,)
    # Magic: 0x454D4201 ("EMB1")
    magic = 0x454D4201
    header = struct.pack("<5i", magic, d, E, H, C)
    # Flatten embeddings in order: column-major? We'll do (d, 256, E) -> flatten as d*256*E
    emb_flat = emb.transpose(0, 1, 2).reshape(-1).astype("<f4")
    W1_flat = W1.astype("<f4").reshape(-1)
    b1_flat = b1.astype("<f4")
    W2_flat = W2.astype("<f4").reshape(-1)
    b2_flat = b2.astype("<f4")
    out = header + emb_flat.tobytes() + W1_flat.tobytes() + b1_flat.tobytes() + W2_flat.tobytes() + b2_flat.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class index (0 or 1).
 * Weights format: magic(0x454D4201), d, E, H, C (int32 each),
 *   embeddings[d][256][E] (float32), W1[d*E][H], b1[H], W2[H][C], b2[C] (all float32, row-major). */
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
    if (nw < 20 || hd[0] != 0x454D4201) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C != 2 || d <= 0 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *flat = malloc(sizeof(float) * (long)d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup and concatenation
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(flat + (long)j * E, e, sizeof(float) * E);
        }

        // Hidden layer: flat (d*E) -> hidden (H)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            const float *w = W1 + (long)h;  // column-major? W1 is (d*E, H) row-major: W1[row*H + col]
            // Actually W1 stored row-major: row = feature index, col = hidden unit.
            // So W1[feature * H + h]
            for (int f = 0; f < d * E; f++) {
                sum += flat[f] * w[f * H];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;  // ReLU
        }

        // Output layer: hidden (H) -> logits (C)
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[(long)h * C + c];
            }
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```