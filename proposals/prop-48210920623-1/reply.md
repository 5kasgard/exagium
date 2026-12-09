```hypothesis
A small feedforward network with learned character embeddings (emb_dim=16) and one ReLU hidden layer (H=64) captures distributed similarities between characters and positions that n-grams miss. Training with Adam on the full 24k examples after tuning on the last 20% should generalize better than Kneser-Ney. If dev accuracy ≤ 0.52, the hypothesis fails.
```

```python
"""Embedding + one hidden layer for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x4D4F444C, int32 d, emb_dim, H, C; then float32
emb[256*emb_dim], W1[(d*emb_dim)*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid for tuning split (last 20% of train.in)
EMB_DIMS = [8, 16, 32]
HIDDEN_SIZES = [32, 64, 128]
LRS = [1e-3, 3e-3]
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 5  # early stopping on validation loss


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(y_true, y_pred):
    return (y_true == y_pred).mean()


def softmax_cross_entropy_grad(logits, y):
    """Return gradient of cross-entropy w.r.t logits, shape (batch, C)."""
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)


def train_eval(X_tr, y_tr, X_val, y_val, emb_dim, H, lr, rng):
    d = X_tr.shape[1]
    C = 65
    # Initialize parameters
    emb = (rng.uniform(-1, 1, (256, emb_dim)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d * emb_dim, H)) * math.sqrt(6.0 / (d * emb_dim))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [emb, W1, b1, W2, b2]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_val_acc = -1.0
    best_params = None
    patience = 0
    n = X_tr.shape[0]
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_tr[idx]
            yb = y_tr[idx]
            # Forward
            # Embedding lookup: (batch, d, emb_dim)
            emb_x = emb[xb]  # (batch, d, emb_dim)
            flat = emb_x.reshape(len(yb), -1)  # (batch, d*emb_dim)
            h_pre = flat @ W1 + b1
            h = np.maximum(h_pre, 0)
            logits = h @ W2 + b2
            # Loss gradient
            g_logits = softmax_cross_entropy_grad(logits, yb).astype(np.float32)
            # Backprop
            g_W2 = h.T @ g_logits + L2 * W2
            g_b2 = g_logits.sum(0)
            g_h = g_logits @ W2.T
            g_h_pre = g_h * (h_pre > 0)
            g_W1 = flat.T @ g_h_pre + L2 * W1
            g_b1 = g_h_pre.sum(0)
            g_flat = g_h_pre @ W1.T  # (batch, d*emb_dim)
            g_emb_x = g_flat.reshape(len(yb), d, emb_dim)
            g_emb = np.zeros_like(emb)
            np.add.at(g_emb, xb, g_emb_x)
            g_emb += L2 * emb
            grads = [g_emb, g_W1, g_b1, g_W2, g_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation accuracy
        emb_x_val = emb[X_val]
        flat_val = emb_x_val.reshape(len(y_val), -1)
        h_val = np.maximum(flat_val @ W1 + b1, 0)
        logits_val = h_val @ W2 + b2
        pred_val = logits_val.argmax(axis=1)
        val_acc = accuracy(y_val, pred_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                break
    return best_val_acc, best_params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    # Split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    best_overall = -1.0
    best_hparams = None
    best_params = None
    for emb_dim in EMB_DIMS:
        for H in HIDDEN_SIZES:
            for lr in LRS:
                rng_sub = np.random.default_rng(SEED + emb_dim * 1000 + H * 10 + int(lr * 10000))
                val_acc, params = train_eval(X_tr, y_tr, X_val, y_val, emb_dim, H, lr, rng_sub)
                if val_acc > best_overall:
                    best_overall = val_acc
                    best_hparams = (emb_dim, H, lr)
                    best_params = params
    print(f"Best tuning: emb_dim={best_hparams[0]}, H={best_hparams[1]}, lr={best_hparams[2]}, val_acc={best_overall:.4f}")
    # Retrain on full data with best hyperparameters
    emb_dim, H, lr = best_hparams
    rng_full = np.random.default_rng(SEED)
    # We'll just continue training from the best_params but on full data for a few epochs
    # For simplicity, we re-run train_eval on full data with no validation (use a dummy validation set of size 1)
    # But we must ensure we don't overfit; we'll train for a fixed number of epochs (e.g., 20) on full data.
    # Since we already have good params, we can fine-tune.
    emb, W1, b1, W2, b2 = best_params
    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n_full = X.shape[0]
    for epoch in range(20):  # fine-tune epochs
        order = rng_full.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            emb_x = emb[xb]
            flat = emb_x.reshape(len(yb), -1)
            h_pre = flat @ W1 + b1
            h = np.maximum(h_pre, 0)
            logits = h @ W2 + b2
            g_logits = softmax_cross_entropy_grad(logits, yb).astype(np.float32)
            g_W2 = h.T @ g_logits + L2 * W2
            g_b2 = g_logits.sum(0)
            g_h = g_logits @ W2.T
            g_h_pre = g_h * (h_pre > 0)
            g_W1 = flat.T @ g_h_pre + L2 * W1
            g_b1 = g_h_pre.sum(0)
            g_flat = g_h_pre @ W1.T
            g_emb_x = g_flat.reshape(len(yb), d, emb_dim)
            g_emb = np.zeros_like(emb)
            np.add.at(g_emb, xb, g_emb_x)
            g_emb += L2 * emb
            grads = [g_emb, g_W1, g_b1, g_W2, g_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    emb, W1, b1, W2, b2 = params
    # Write weights.bin
    magic = 0x4D4F444C  # "MODL"
    out = struct.pack("<5i", magic, d, emb_dim, H, C)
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
/* Embedding + one hidden layer inference: ./infer weights.bin in.rec N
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
    if (nw < 20 || hd[0] != 0x4D4F444C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], emb_dim = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || emb_dim <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 20L + 4L * (256L * emb_dim + (long)d * emb_dim * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + 256L * emb_dim;
    const float *b1 = W1 + (long)d * emb_dim * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float *emb_concat = malloc(sizeof(float) * d * emb_dim);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Embedding lookup and concatenation
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * emb_dim;
            memcpy(emb_concat + j * emb_dim, e, sizeof(float) * emb_dim);
        }
        // Hidden layer: ReLU(emb_concat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int k = 0; k < d * emb_dim; k++) {
                sum += emb_concat[k] * W1[(long)k * H + h];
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
    return 0;
}
```