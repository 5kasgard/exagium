```hypothesis
We propose "label-shared": a neural network with shared token embeddings across all 16 positions plus learned positional embeddings, followed by a ReLU hidden layer and a linear output. Weight sharing allows generalization across positions, which is crucial for character-level language modeling where the same character has similar predictive value regardless of position. This should beat Kneser-Ney by capturing longer-range dependencies and smoothing via embeddings. If dev accuracy does not exceed 0.5157, the approach fails.
```

```python
"""label-shared: shared token embeddings + positional embeddings + one ReLU layer.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy + stdlib only."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split (last 20% of train.in)
GRID = [
    {"D": 16, "H": 64, "lr": 3e-3, "L2": 1e-4, "batch": 64, "epochs": 50},
    {"D": 32, "H": 128, "lr": 3e-3, "L2": 1e-4, "batch": 64, "epochs": 50},
    {"D": 64, "H": 256, "lr": 1e-3, "L2": 1e-4, "batch": 64, "epochs": 50},
]
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(d, D, H, C, rng):
    # token embeddings: 256 x D
    E = (rng.normal(0, 0.01, (256, D))).astype(np.float32)
    # positional embeddings: d x D
    P = (rng.normal(0, 0.01, (d, D))).astype(np.float32)
    # hidden layer: (d*D) -> H
    W1 = (rng.uniform(-1, 1, (d * D, H)) * math.sqrt(6.0 / (d * D))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # output layer: H -> C
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return {"E": E, "P": P, "W1": W1, "b1": b1, "W2": W2, "b2": b2}

def forward(params, X, d, D, H, C):
    # X: (n, d) uint8
    n = X.shape[0]
    # Embedding lookup: (n, d, D)
    emb = params["E"][X] + params["P"][np.newaxis, :, :]  # broadcasting
    # Flatten to (n, d*D)
    flat = emb.reshape(n, d * D)
    # Hidden layer
    hidden = np.maximum(flat @ params["W1"] + params["b1"], 0, dtype=np.float32)
    # Output logits
    logits = hidden @ params["W2"] + params["b2"]
    return logits, hidden, flat

def loss_and_grad(params, X, y, d, D, H, C, L2):
    n = X.shape[0]
    logits, hidden, flat = forward(params, X, d, D, H, C)
    # Softmax + cross-entropy
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    log_probs = np.log(probs + 1e-12)
    loss = -log_probs[np.arange(n), y].mean()
    # Gradient of loss w.r.t logits
    dlogits = probs.copy()
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n
    # Output layer gradients
    dW2 = hidden.T @ dlogits + L2 * params["W2"]
    db2 = dlogits.sum(axis=0)
    # Hidden layer gradients
    dhidden = dlogits @ params["W2"].T
    dhidden[hidden <= 0] = 0.0  # ReLU gradient
    # Input to hidden gradients
    dW1 = flat.T @ dhidden + L2 * params["W1"]
    db1 = dhidden.sum(axis=0)
    # Embedding gradients (shared across positions)
    demb = (dhidden @ params["W1"].T).reshape(n, d, D)
    # Token embedding gradient: sum over positions and batch
    dE = np.zeros((256, D), np.float32)
    np.add.at(dE, X, demb)
    # Positional embedding gradient: sum over batch
    dP = demb.sum(axis=0)
    grads = {"E": dE, "P": dP, "W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
    return loss, grads

def adam_update(params, grads, state, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    for key in params:
        g = grads[key]
        m, v = state[key]
        m *= beta1; m += (1 - beta1) * g
        v *= beta2; v += (1 - beta2) * g * g
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        params[key] -= lr * m_hat / (np.sqrt(v_hat) + eps)

def accuracy(params, X, y, d, D, H, C):
    logits, _, _ = forward(params, X, d, D, H, C)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_model(X_train, y_train, X_val, y_val, d, C, cfg, rng):
    D, H = cfg["D"], cfg["H"]
    params = init_params(d, D, H, C, rng)
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    n = X_train.shape[0]
    batch = cfg["batch"]
    lr = cfg["lr"]
    L2 = cfg["L2"]
    epochs = cfg["epochs"]
    t = 0
    best_val = -1.0
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            Xb, yb = X_train[idx], y_train[idx]
            loss, grads = loss_and_grad(params, Xb, yb, d, D, H, C, L2)
            t += 1
            adam_update(params, grads, state, t, lr)
        val_acc = accuracy(params, X_val, y_val, d, D, H, C)
        if val_acc > best_val:
            best_val = val_acc
            best_params = {k: v.copy() for k, v in params.items()}
    return best_params, best_val

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 16
    C = card["classes"]         # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    best_cfg = None
    best_val_acc = -1.0
    best_params = None
    for cfg in GRID:
        params, val_acc = train_model(X_train, y_train, X_val, y_val, d, C, cfg, rng)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_cfg = cfg
            best_params = params
    # Retrain on full data with best config
    print(f"Best config: {best_cfg}, val_acc: {best_val_acc:.4f}", file=sys.stderr)
    # Retrain for a few more epochs on full data
    full_params = init_params(d, best_cfg["D"], best_cfg["H"], C, rng)
    # Use the best_params as initialization? We'll just continue training from best_params.
    full_params = best_params
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in full_params.items()}
    n_full = X.shape[0]
    batch = best_cfg["batch"]
    lr = best_cfg["lr"]
    L2 = best_cfg["L2"]
    epochs = best_cfg["epochs"]
    t = 0
    for epoch in range(epochs):
        order = rng.permutation(n_full)
        for s in range(0, n_full, batch):
            idx = order[s:s + batch]
            Xb, yb = X[idx], y[idx]
            loss, grads = loss_and_grad(full_params, Xb, yb, d, best_cfg["D"], best_cfg["H"], C, L2)
            t += 1
            adam_update(full_params, grads, state, t, lr)
    # Save weights
    D, H = best_cfg["D"], best_cfg["H"]
    magic = 0x53484152  # "SHAR"
    header = struct.pack("<5i", magic, d, D, H, C)
    # Order: E (256*D), P (d*D), W1 (d*D*H), b1 (H), W2 (H*C), b2 (C)
    out = header
    out += full_params["E"].astype("<f4").tobytes()
    out += full_params["P"].astype("<f4").tobytes()
    out += full_params["W1"].astype("<f4").tobytes()
    out += full_params["b1"].astype("<f4").tobytes()
    out += full_params["W2"].astype("<f4").tobytes()
    out += full_params["b2"].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-shared inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    if (nw < 20 || hd[0] != 0x53484152) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 20L + 4L * (256L * D + (long)d * D + (long)d * D * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }
    const float *E = (const float *)(hd + 5);
    const float *P = E + 256L * D;
    const float *W1 = P + (long)d * D;
    const float *b1 = W1 + (long)d * D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(sizeof(float) * d * D);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Embedding lookup: emb[j*D + k] = E[xi[j]*D + k] + P[j*D + k]
        for (int j = 0; j < d; j++) {
            const float *e = E + (long)xi[j] * D;
            const float *p = P + (long)j * D;
            float *out = emb + (long)j * D;
            for (int kk = 0; kk < D; kk++) out[kk] = e[kk] + p[kk];
        }
        // Hidden layer: hidden = ReLU(emb * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            const float *w = W1 + (long)h * d * D;
            for (int idx = 0; idx < d * D; idx++) sum += emb[idx] * w[idx];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // Output layer: logits = hidden * W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            const float *w = W2 + (long)c * H;
            for (int h = 0; h < H; h++) sum += hidden[h] * w[h];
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