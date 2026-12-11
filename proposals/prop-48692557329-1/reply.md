```hypothesis
Family: label-emb-mlp, an MLP with per-position byte embeddings (emb_dim=16) and one ReLU hidden layer (hidden_dim=128).  
Why: Embeddings reduce dimensionality vs one-hot, capture byte similarities, and the hidden layer models interactions across positions.  
Should beat label-kn (0.5157) by learning distributed representations; if dev accuracy < 0.45, the hypothesis fails.
```

```python
"""label-emb-mlp: MLP with per-position byte embeddings and one ReLU hidden layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x454D424D, d, emb_dim, H, C; float32 embeddings[d][256][emb_dim],
W1[(d*emb_dim)][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid for tuning split (last 20% of train.in)
GRID = [
    {"emb_dim": 8, "H": 64, "lr": 1e-3, "epochs": 15},
    {"emb_dim": 8, "H": 128, "lr": 1e-3, "epochs": 15},
    {"emb_dim": 16, "H": 64, "lr": 1e-3, "epochs": 15},
    {"emb_dim": 16, "H": 128, "lr": 3e-3, "epochs": 20},
]
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS_FULL = 30


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_cross_entropy_grad(logits, y):
    """Return gradient of cross-entropy w.r.t logits (already averaged over batch)."""
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)


def train_model(X, y, emb_dim, H, lr, epochs, rng, d=16, C=65):
    n, _ = X.shape
    # Initialize embeddings: (d, 256, emb_dim)
    scale = math.sqrt(6.0 / (256 + emb_dim))
    emb = (rng.uniform(-1, 1, (d, 256, emb_dim)) * scale).astype(np.float32)
    # Hidden layer
    in_dim = d * emb_dim
    scale1 = math.sqrt(6.0 / in_dim)
    W1 = (rng.uniform(-1, 1, (in_dim, H)) * scale1).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # Output layer
    scale2 = math.sqrt(6.0 / H)
    W2 = (rng.uniform(-1, 1, (H, C)) * scale2).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(epochs, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            # Forward
            # Embedding lookup: (batch, d, emb_dim)
            e = emb[:, xb.T].transpose(1, 0, 2)  # (batch, d, emb_dim)
            flat = e.reshape(len(yb), -1)        # (batch, d*emb_dim)
            h = flat @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            # Loss gradient
            g_logits = softmax_cross_entropy_grad(logits, yb).astype(np.float32)
            # Backprop
            g_W2 = h_relu.T @ g_logits + L2 * W2
            g_b2 = g_logits.sum(0)
            g_h_relu = g_logits @ W2.T
            g_h = g_h_relu * (h > 0)
            g_W1 = flat.T @ g_h + L2 * W1
            g_b1 = g_h.sum(0)
            g_flat = g_h @ W1.T
            g_e = g_flat.reshape(len(yb), d, emb_dim).transpose(1, 0, 2)  # (d, batch, emb_dim)
            # Accumulate embedding gradients
            g_emb = np.zeros_like(emb)
            for j in range(d):
                np.add.at(g_emb[j], xb[:, j], g_e[j])

            grads = [g_emb, g_W1, g_b1, g_W2, g_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def evaluate(params, X, y, d=16, C=65):
    emb, W1, b1, W2, b2 = params
    n = X.shape[0]
    correct = 0
    for s in range(0, n, 1024):
        xb = X[s:s+1024]
        yb = y[s:s+1024]
        e = emb[:, xb.T].transpose(1, 0, 2)
        flat = e.reshape(len(yb), -1)
        h = np.maximum(flat @ W1 + b1, 0)
        logits = h @ W2 + b2
        pred = logits.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    # Split: last 20% for tuning
    val_size = n // 5
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_cfg = None

    for cfg in GRID:
        rng_cfg = np.random.default_rng(SEED + hash(str(cfg)) % 2**32)
        params = train_model(X_train, y_train, cfg["emb_dim"], cfg["H"], cfg["lr"], cfg["epochs"], rng_cfg, d, C)
        acc = evaluate(params, X_val, y_val, d, C)
        if acc > best_acc:
            best_acc = acc
            best_params = params
            best_cfg = cfg
        print(f"Config {cfg}: val_acc={acc:.4f}", file=sys.stderr)

    # Retrain on full data with best config
    print(f"Best config: {best_cfg}, val_acc={best_acc:.4f}", file=sys.stderr)
    rng_full = np.random.default_rng(SEED + 12345)
    final_params = train_model(X, y, best_cfg["emb_dim"], best_cfg["H"], best_cfg["lr"],
                               MAX_EPOCHS_FULL, rng_full, d, C)

    emb, W1, b1, W2, b2 = final_params
    emb_dim = best_cfg["emb_dim"]
    H = best_cfg["H"]
    # Pack weights
    # Header: magic, d, emb_dim, H, C
    header = struct.pack("<5i", 0x454D424D, d, emb_dim, H, C)
    # Embeddings: (d, 256, emb_dim) -> flatten
    emb_bytes = emb.astype("<f4").tobytes()
    W1_bytes = W1.astype("<f4").tobytes()
    b1_bytes = b1.astype("<f4").tobytes()
    W2_bytes = W2.astype("<f4").tobytes()
    b2_bytes = b2.astype("<f4").tobytes()
    out = header + emb_bytes + W1_bytes + b1_bytes + W2_bytes + b2_bytes
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emb-mlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: magic 0x454D424D, d, emb_dim, H, C (int32 each).
 * Then float32 arrays: embeddings[d][256][emb_dim], W1[(d*emb_dim)][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], emb_dim = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || emb_dim <= 0 || H <= 0) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected = 20
        + 4L * d * 256 * emb_dim
        + 4L * (d * emb_dim) * H
        + 4L * H
        + 4L * H * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + d * 256 * emb_dim;
    const float *b1 = W1 + (long)d * emb_dim * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *flat = malloc(sizeof(float) * d * emb_dim);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * emb_dim;
            memcpy(flat + j * emb_dim, e, sizeof(float) * emb_dim);
        }

        // Hidden layer: ReLU(flat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < d * emb_dim; f++) sum += flat[f] * W1[(long)f * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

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