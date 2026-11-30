```hypothesis
We propose a two-hidden-layer MLP (label-mlp2h) with ReLU activations. The first layer uses per-position byte embeddings (like the table family), capturing local patterns; two hidden layers allow modeling higher-order interactions between positions. This should improve accuracy over the linear model while keeping inference cost moderate (similar to linear if hidden sizes are chosen appropriately). If validation accuracy does not exceed label-linear (0.3375) on the tuning split, the model does not justify its complexity.
```

```python
"""Two-hidden-layer MLP with per-position embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports weights as: magic 0x54424C33, d, H1, H2, C; float32 T1[d][256][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (same as label-linear)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
# Grid for H1, H2 (tuned on last 20% of train.in)
HIDDEN_GRID = [(32, 32), (64, 32), (32, 64), (64, 64)]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def split_data(X, y, val_frac=0.2):
    n = X.shape[0]
    val_size = int(n * val_frac)
    train_size = n - val_size
    return (X[:train_size], y[:train_size]), (X[train_size:], y[train_size:])


def init_params(d, H1, H2, C, rng):
    # E: list of d arrays (256, H1)
    E = [(rng.uniform(-1, 1, (256, H1)) * math.sqrt(6.0 / (256 * d))).astype(np.float32) for _ in range(d)]
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    return E, b1, W2, b2, W3, b3


def forward(E, b1, W2, b2, W3, b3, X_batch):
    """X_batch: (batch, d) uint8 indices. Returns logits, h1, h1_relu, h2, h2_relu."""
    batch = X_batch.shape[0]
    H1 = b1.shape[0]
    h1 = np.tile(b1, (batch, 1))  # (batch, H1)
    for j in range(len(E)):
        h1 += E[j][X_batch[:, j]]
    h1_relu = np.maximum(h1, 0)
    h2 = h1_relu @ W2 + b2
    h2_relu = np.maximum(h2, 0)
    logits = h2_relu @ W3 + b3
    return logits, h1, h1_relu, h2, h2_relu


def loss_and_grad(logits, y_batch, h1, h1_relu, h2, h2_relu, E, W2, W3, L2):
    batch = logits.shape[0]
    C = logits.shape[1]
    # Softmax cross-entropy gradient
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(batch), y_batch] -= 1.0
    dlogits = probs / batch  # (batch, C)

    # Output layer
    dW3 = h2_relu.T @ dlogits + L2 * W3
    db3 = dlogits.sum(axis=0)

    # Second hidden layer
    dh2_relu = dlogits @ W3.T
    dh2 = dh2_relu * (h2 > 0)
    dW2 = h1_relu.T @ dh2 + L2 * W2
    db2 = dh2.sum(axis=0)

    # First hidden layer
    dh1_relu = dh2 @ W2.T
    dh1 = dh1_relu * (h1 > 0)
    db1 = dh1.sum(axis=0)

    # Embeddings
    dE = [np.zeros_like(e) for e in E]
    for i in range(batch):
        for j, e in enumerate(E):
            idx = X_batch[i, j]
            dE[j][idx] += dh1[i]

    return dE, db1, dW2, db2, dW3, db3


def adam_update(params, grads, states, t, lr=LR):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = states[i]
        m *= 0.9
        m += 0.1 * g
        v *= 0.999
        v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)


def evaluate(E, b1, W2, b2, W3, b3, X, y):
    batch_size = 1024
    correct = 0
    for i in range(0, len(X), batch_size):
        xb = X[i:i+batch_size]
        yb = y[i:i+batch_size]
        logits, _, _, _, _ = forward(E, b1, W2, b2, W3, b3, xb)
        pred = logits.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / len(X)


def train_model(X_train, y_train, X_val, y_val, H1, H2, C, rng):
    d = X_train.shape[1]
    E, b1, W2, b2, W3, b3 = init_params(d, H1, H2, C, rng)
    params = [b1, W2, b2, W3, b3] + E
    states = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = len(X_train)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_train[idx], y_train[idx]
            logits, h1, h1_relu, h2, h2_relu = forward(E, b1, W2, b2, W3, b3, xb)
            dE, db1, dW2, db2, dW3, db3 = loss_and_grad(logits, yb, h1, h1_relu, h2, h2_relu, E, W2, W3, L2)
            grads = [db1, dW2, db2, dW3, db3] + dE
            t += 1
            adam_update(params, grads, states, t)

    val_acc = evaluate(E, b1, W2, b2, W3, b3, X_val, y_val)
    return val_acc, (E, b1, W2, b2, W3, b3)


def export_weights(E, b1, W2, b2, W3, b3, path):
    d = len(E)
    H1 = b1.shape[0]
    H2 = b2.shape[0]
    C = b3.shape[0]
    magic = 0x54424C33
    header = struct.pack("<5i", magic, d, H1, H2, C)
    # T1: d * 256 * H1
    T1 = np.stack(E, axis=0).astype("<f4")  # (d, 256, H1)
    body = T1.tobytes()
    body += b1.astype("<f4").tobytes()
    body += W2.astype("<f4").tobytes()
    body += b2.astype("<f4").tobytes()
    body += W3.astype("<f4").tobytes()
    body += b3.astype("<f4").tobytes()
    with open(path, "wb") as f:
        f.write(header + body)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]

    rng = np.random.default_rng(SEED)
    (X_train, y_train), (X_val, y_val) = split_data(X, y, 0.2)

    best_acc = -1.0
    best_params = None
    best_H1 = best_H2 = 0
    for H1, H2 in HIDDEN_GRID:
        val_acc, params = train_model(X_train, y_train, X_val, y_val, H1, H2, C, rng)
        if val_acc > best_acc:
            best_acc = val_acc
            best_params = params
            best_H1, best_H2 = H1, H2
        print(f"H1={H1}, H2={H2}, val_acc={val_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best H1, H2
    print(f"Best: H1={best_H1}, H2={best_H2}, val_acc={best_acc:.4f}", file=sys.stderr)
    rng = np.random.default_rng(SEED)
    final_params = train_model(X, y, X_val[:1], y_val[:1], best_H1, best_H2, C, rng)[1]
    export_weights(*final_params, sys.argv[4])


if __name__ == "__main__":
    main()
```

```c
/* Two-hidden-layer MLP inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: one byte class index.
 * Weights format: magic 0x54424C33, d, H1, H2, C; float32 T1[d][256][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C] */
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
    if (nw < 20 || hd[0] != 0x54424C33) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *T1 = (const float *)(hd + 5);
    const float *b1 = T1 + (long)d * 256 * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // First layer: h1 = b1 + sum_j T1[j][xi[j]]
        memcpy(h1, b1, sizeof(float) * H1);
        for (int j = 0; j < d; j++) {
            const float *t = T1 + ((long)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) h1[u] += t[u];
        }
        // ReLU
        for (int u = 0; u < H1; u++) if (h1[u] < 0.0f) h1[u] = 0.0f;

        // Second layer: h2 = b2 + h1 @ W2
        memcpy(h2, b2, sizeof(float) * H2);
        for (int u = 0; u < H1; u++) {
            float hu = h1[u];
            if (hu == 0.0f) continue;
            const float *w = W2 + (long)u * H2;
            for (int v = 0; v < H2; v++) h2[v] += hu * w[v];
        }
        // ReLU
        for (int v = 0; v < H2; v++) if (h2[v] < 0.0f) h2[v] = 0.0f;

        // Output layer: logits = b3 + h2 @ W3
        memcpy(logits, b3, sizeof(float) * C);
        for (int v = 0; v < H2; v++) {
            float hv = h2[v];
            if (hv == 0.0f) continue;
            const float *w = W3 + (long)v * C;
            for (int c = 0; c < C; c++) logits[c] += hv * w[c];
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```