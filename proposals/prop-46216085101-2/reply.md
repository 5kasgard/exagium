```hypothesis
The label-embmlp family uses position-specific byte embeddings (E=32) followed by a single ReLU hidden layer (H=128). This captures non-linear interactions between context positions while keeping inference fast due to low-dimensional embeddings. It should beat label-linear (0.3375) on dev accuracy because the linear model cannot model feature interactions, and the embedding layer acts as a learned compression. If dev accuracy does not exceed 0.34 or inference cost exceeds 2x label-linear, the hypothesis is falsified.
```

```python
"""label-embmlp: position-specific byte embeddings + one ReLU hidden layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports weights as: magic(0x454D424C), d, E, H, C; then float32 arrays:
emb[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 5
# Hyperparameter grid for tuning split
GRID_E = [16, 32, 64]
GRID_H = [64, 128]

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
    return X[:train_size], y[:train_size], X[train_size:], y[train_size:]

def init_params(d, E, H, C, rng):
    # embeddings: (d, 256, E)
    emb = (rng.uniform(-0.1, 0.1, (d, 256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    # W1: (d*E, H)
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: (H, C)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return emb, W1, b1, W2, b2

def forward(emb, W1, b1, W2, b2, X_batch):
    # X_batch: (B, d) uint8
    B, d = X_batch.shape
    E = emb.shape[2]
    # Embedding lookup: (B, d, E)
    emb_seq = emb[np.arange(d), X_batch.T].transpose(1, 0, 2)  # (B, d, E)
    flat = emb_seq.reshape(B, d * E)  # (B, d*E)
    hidden = flat @ W1 + b1  # (B, H)
    hidden_relu = np.maximum(hidden, 0)
    logits = hidden_relu @ W2 + b2  # (B, C)
    return flat, hidden, hidden_relu, logits

def loss_and_grad(flat, hidden, hidden_relu, logits, y_batch, emb, W1, b1, W2, b2, X_batch, L2):
    B = y_batch.shape[0]
    # Softmax cross-entropy gradient
    logits_max = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - logits_max)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(B), y_batch] -= 1.0
    grad_logits = probs / B  # (B, C)
    # Gradients for W2, b2
    grad_W2 = hidden_relu.T @ grad_logits + L2 * W2
    grad_b2 = grad_logits.sum(axis=0)
    # Backprop to hidden_relu
    grad_hidden_relu = grad_logits @ W2.T  # (B, H)
    # ReLU gradient
    grad_hidden = grad_hidden_relu * (hidden > 0)  # (B, H)
    # Gradients for W1, b1
    grad_W1 = flat.T @ grad_hidden + L2 * W1
    grad_b1 = grad_hidden.sum(axis=0)
    # Backprop to flat
    grad_flat = grad_hidden @ W1.T  # (B, d*E)
    # Reshape to (B, d, E)
    d = X_batch.shape[1]
    E = emb.shape[2]
    grad_emb_seq = grad_flat.reshape(B, d, E)  # (B, d, E)
    # Accumulate embedding gradients
    grad_emb = np.zeros_like(emb)
    for j in range(d):
        bytes_j = X_batch[:, j]  # (B,)
        # For each position j, add grad_emb_seq[:, j, :] to grad_emb[j, bytes_j, :]
        np.add.at(grad_emb[j], bytes_j, grad_emb_seq[:, j, :])
    grad_emb += L2 * emb
    return grad_emb, grad_W1, grad_b1, grad_W2, grad_b2

def accuracy(emb, W1, b1, W2, b2, X, y):
    _, _, _, logits = forward(emb, W1, b1, W2, b2, X)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def train_model(X_train, y_train, X_val, y_val, d, C, E, H, rng):
    emb, W1, b1, W2, b2 = init_params(d, E, H, C, rng)
    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    best_val_acc = -1.0
    best_params = None
    best_epoch = 0
    n = X_train.shape[0]
    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            X_batch = X_train[idx]
            y_batch = y_train[idx]
            flat, hidden, hidden_relu, logits = forward(emb, W1, b1, W2, b2, X_batch)
            grads = loss_and_grad(flat, hidden, hidden_relu, logits, y_batch,
                                  emb, W1, b1, W2, b2, X_batch, L2)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        val_acc = accuracy(emb, W1, b1, W2, b2, X_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            best_epoch = epoch
        elif epoch - best_epoch >= PATIENCE:
            break
    return best_params, best_epoch, best_val_acc

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    rng = np.random.default_rng(SEED)
    # Split for tuning
    X_train, y_train, X_val, y_val = split_data(X, y, 0.2)
    best_overall = None
    best_epoch_overall = 0
    best_val_acc_overall = -1.0
    best_E = GRID_E[0]
    best_H = GRID_H[0]
    for E in GRID_E:
        for H in GRID_H:
            params, epoch, val_acc = train_model(X_train, y_train, X_val, y_val, d, C, E, H, rng)
            print(f"E={E}, H={H}: val_acc={val_acc:.4f}, epoch={epoch}", file=sys.stderr)
            if val_acc > best_val_acc_overall:
                best_val_acc_overall = val_acc
                best_overall = params
                best_epoch_overall = epoch
                best_E = E
                best_H = H
    print(f"Best: E={best_E}, H={best_H}, val_acc={best_val_acc_overall:.4f}, epoch={best_epoch_overall}", file=sys.stderr)
    # Retrain on full data for best_epoch_overall epochs
    emb, W1, b1, W2, b2 = best_overall
    # Re-initialize Adam state
    params = [emb, W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    n = X.shape[0]
    for epoch in range(best_epoch_overall):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            X_batch = X[idx]
            y_batch = y[idx]
            flat, hidden, hidden_relu, logits = forward(emb, W1, b1, W2, b2, X_batch)
            grads = loss_and_grad(flat, hidden, hidden_relu, logits, y_batch,
                                  emb, W1, b1, W2, b2, X_batch, L2)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # Pack weights
    MAGIC = 0x454D424C  # 'EMBL'
    E = best_E
    H = best_H
    # Order: emb[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C]
    emb_flat = emb.astype("<f4").tobytes()
    W1_flat = W1.astype("<f4").tobytes()
    b1_flat = b1.astype("<f4").tobytes()
    W2_flat = W2.astype("<f4").tobytes()
    b2_flat = b2.astype("<f4").tobytes()
    header = struct.pack("<5i", MAGIC, d, E, H, C)
    out = header + emb_flat + W1_flat + b1_flat + W2_flat + b2_flat
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte class index.
 * Weights format: magic(0x454D424C), d, E, H, C (int32 little-endian),
 * then float32 arrays: emb[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected = 20
        + 4L * d * 256 * E
        + 4L * d * E * H
        + 4L * H
        + 4L * H * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }
    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + d * 256 * E;
    const float *b1 = W1 + d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *flat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Embedding lookup and concatenation
        for (int j = 0; j < d; j++) {
            const float *e = emb + (j * 256 + xi[j]) * E;
            memcpy(flat + j * E, e, E * sizeof(float));
        }
        // Hidden layer: ReLU(flat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < d * E; f++) sum += flat[f] * W1[f * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // Output layer: hidden * W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(flat); free(hidden); free(logits);
    if (x) free(x);
    return 0;
}
```