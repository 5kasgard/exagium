```hypothesis
A shallow neural network with learned character embeddings and one hidden ReLU layer can capture n-gram statistics while generalizing via dense representations, outperforming interpolated Kneser-Ney on this character-level task. The model uses 16-byte context, embeds each byte into 32 dimensions, projects to a 128-unit hidden layer, and predicts 65 classes. If dev accuracy does not exceed 0.52, the approach fails to beat the n-gram baseline.
```

```python
"""label-embedmlp: character embedding + one hidden ReLU layer for next-byte prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all data.
Weights format: magic 0x4C424D45, int32 d,E,H,C,L; float32 embed[256*E], W1[(d*E)*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid for tuning
GRID = [
    {"E": 16, "H": 64, "lr": 1e-3, "l2": 1e-4, "epochs": 30},
    {"E": 32, "H": 128, "lr": 3e-3, "l2": 1e-4, "epochs": 30},
    {"E": 64, "H": 256, "lr": 1e-3, "l2": 1e-5, "epochs": 30},
]
SEED = 1
BATCH = 64

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    """Return gradient of cross-entropy w.r.t logits (already averaged over batch)."""
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)

def train_model(X, y, X_val, y_val, hp, rng):
    d = X.shape[1]
    C = 65
    E, H, lr, l2, epochs = hp["E"], hp["H"], hp["lr"], hp["l2"], hp["epochs"]
    # Parameters
    embed = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [embed, W1, b1, W2, b2]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    best_val_acc = -1.0
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # Forward
            # Embedding lookup: (batch, d, E)
            emb = embed[xb]  # (batch, d, E)
            flat = emb.reshape(len(xb), -1)  # (batch, d*E)
            h_pre = flat @ W1 + b1
            h = np.maximum(h_pre, 0, dtype=np.float32)
            logits = h @ W2 + b2
            # Loss gradient
            g_logits = softmax_cross_entropy_grad(logits, yb).astype(np.float32)
            # Backward
            g_W2 = h.T @ g_logits
            g_b2 = g_logits.sum(axis=0)
            g_h = g_logits @ W2.T
            g_h[h_pre <= 0] = 0.0  # ReLU grad
            g_W1 = flat.T @ g_h
            g_b1 = g_h.sum(axis=0)
            # Embedding gradients: scatter-add
            g_emb = np.zeros_like(embed)
            # g_h shape (batch, H), W1 shape (d*E, H)
            # Need to propagate to each embedding position
            g_flat = g_h @ W1.T  # (batch, d*E)
            g_emb_seq = g_flat.reshape(len(xb), d, E)
            # Accumulate gradients for each byte value
            np.add.at(g_emb, xb, g_emb_seq)
            grads = [g_emb, g_W1, g_b1, g_W2, g_b2]
            # Adam update with L2 on weights (not biases)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                if i in (0, 1, 3):  # embed, W1, W2
                    gr += l2 * p
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation accuracy
        emb_val = embed[X_val]
        flat_val = emb_val.reshape(len(X_val), -1)
        h_val = np.maximum(flat_val @ W1 + b1, 0)
        logits_val = h_val @ W2 + b2
        preds = logits_val.argmax(axis=1)
        val_acc = (preds == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val_acc

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16 and C == 65
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    best_hp = None
    best_val = -1.0
    best_weights = None
    for hp in GRID:
        # Use a deterministic sub-seed for each config
        sub_rng = np.random.default_rng(SEED + hash(tuple(hp.items())) % 2**32)
        weights, val_acc = train_model(X_train, y_train, X_val, y_val, hp, sub_rng)
        if val_acc > best_val:
            best_val = val_acc
            best_hp = hp
            best_weights = weights
    # Retrain on full data with best hyperparameters
    final_rng = np.random.default_rng(SEED + 12345)
    final_weights, _ = train_model(X, y, X_val, y_val, best_hp, final_rng)
    embed, W1, b1, W2, b2 = final_weights
    # Pack weights
    magic = 0x4C424D45  # 'EMBL' little-endian
    d, E, H, C, L = d, best_hp["E"], best_hp["H"], C, 1
    header = struct.pack("<5i", magic, d, E, H, C, L)
    body = (
        embed.astype("<f4").tobytes() +
        W1.astype("<f4").tobytes() +
        b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-embedmlp inference: ./infer weights.bin in.rec N
 * Input: 16-byte records. Output: one-byte class index per record.
 * Weights format: magic 0x4C424D45, int32 d,E,H,C,L; float32 embed[256*E], W1[(d*E)*H], b1[H], W2[H*C], b2[C]. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4C424D45) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4], L = hd[5];
    if (d != 16 || C != 65 || L != 1 || E <= 0 || H <= 0 ||
        nw != 24 + 4L * ((long)256 * E + (long)d * E * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size or dims\n"); return 3; }
    const float *embed = (const float *)(hd + 6);
    const float *W1 = embed + 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Build concatenated embedding vector
        for (int j = 0; j < d; j++) {
            const float *e = embed + (long)xi[j] * E;
            memcpy(concat + j * E, e, E * sizeof(float));
        }
        // Hidden layer: ReLU(concat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int k = 0; k < d * E; k++) sum += concat[k] * W1[(long)k * H + h];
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