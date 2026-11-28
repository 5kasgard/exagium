```hypothesis
Family: label-embed-mlp. Learned byte embeddings (size E) concatenated across the 16 positions feed a single ReLU hidden layer (size H) followed by a linear output layer. This captures positional interactions and non-linearities missed by the linear model while keeping inference fast (small dense matvecs). If dev accuracy does not exceed 0.34 with similar or lower CPU cost, the hypothesis fails.
```

```python
"""label-embed-mlp: byte embeddings + one ReLU layer for next-char prediction.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split (last 20% of train)
E_GRID = [8, 16, 32]
H_GRID = [32, 64, 128]
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
PATIENCE = 5
VAL_FRAC = 0.2  # last 20% for tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_val_split(X, y, val_frac, rng):
    n = X.shape[0]
    val_size = int(n * val_frac)
    idx = rng.permutation(n)
    train_idx, val_idx = idx[:-val_size], idx[-val_size:]
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]


def init_params(V, d, E, H, C, rng):
    # He init for ReLU
    scale_emb = 1.0 / math.sqrt(E)
    emb = (rng.normal(0, scale_emb, (V, E))).astype(np.float32)
    scale1 = math.sqrt(2.0 / (d * E))
    W1 = (rng.normal(0, scale1, (d * E, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    scale2 = math.sqrt(2.0 / H)
    W2 = (rng.normal(0, scale2, (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return emb, W1, b1, W2, b2


def forward(emb, W1, b1, W2, b2, X):
    # X: (B, d) uint8
    B, d = X.shape
    E = emb.shape[1]
    # Embedding lookup
    flat_emb = emb[X.ravel()].reshape(B, d * E)  # (B, d*E)
    h_pre = flat_emb @ W1 + b1
    h = np.maximum(h_pre, 0, dtype=np.float32)
    logits = h @ W2 + b2
    return flat_emb, h_pre, h, logits


def loss_and_grad(flat_emb, h_pre, h, logits, y, W1, W2, L2):
    B = logits.shape[0]
    # Softmax cross-entropy
    logits_max = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - logits_max, dtype=np.float32)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    dlogits = (probs / B).astype(np.float32)
    # Gradients
    dW2 = h.T @ dlogits + L2 * W2
    db2 = dlogits.sum(axis=0)
    dh = dlogits @ W2.T
    dh[h_pre <= 0] = 0
    dW1 = flat_emb.T @ dh + L2 * W1
    db1 = dh.sum(axis=0)
    demb_flat = dh @ W1.T  # (B, d*E)
    return dW1, db1, dW2, db2, demb_flat


def adam_update(params, grads, states, t, lr):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = states[i]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)


def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()


def train_run(X_tr, y_tr, X_val, y_val, d, E, H, C, rng):
    V = 256
    emb, W1, b1, W2, b2 = init_params(V, d, E, H, C, rng)
    params = [emb, W1, b1, W2, b2]
    states = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X_tr.shape[0]
    best_val_acc = -1.0
    best_params = None
    patience_cnt = 0
    t = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            flat_emb, h_pre, h, logits = forward(emb, W1, b1, W2, b2, Xb)
            dW1, db1, dW2, db2, demb_flat = loss_and_grad(flat_emb, h_pre, h, logits, yb, W1, W2, L2)
            # Accumulate embedding gradients
            demb = np.zeros_like(emb)
            B, d = Xb.shape
            for j in range(d):
                np.add.at(demb, Xb[:, j], demb_flat[:, j * E:(j + 1) * E])
            grads = [demb, dW1, db1, dW2, db2]
            t += 1
            adam_update(params, grads, states, t, LR)
        # Validation
        _, _, _, val_logits = forward(emb, W1, b1, W2, b2, X_val)
        val_acc = accuracy(val_logits, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                break
    return best_params, best_val_acc


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    V = 256
    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    # Split for tuning
    rng = np.random.default_rng(SEED)
    X_tr, y_tr, X_val, y_val = train_val_split(X, y, VAL_FRAC, rng)
    # Grid search
    best_score = -1.0
    best_E, best_H = None, None
    best_final_params = None
    for E in E_GRID:
        for H in H_GRID:
            # Use a deterministic seed per config
            config_seed = SEED * 1000 + E * 100 + H
            config_rng = np.random.default_rng(config_seed)
            params, val_acc = train_run(X_tr, y_tr, X_val, y_val, d, E, H, C, config_rng)
            if val_acc > best_score:
                best_score = val_acc
                best_E, best_H = E, H
                best_final_params = params
    # Retrain on full data with best hyperparameters
    final_rng = np.random.default_rng(SEED)
    # We'll just continue training from the best params on full data for a few epochs
    # But to keep it simple and deterministic, we retrain from scratch on full data with best_E, best_H
    # using the same training procedure but without validation split.
    # However, we must ensure reproducibility: we'll train on full data with a fixed seed and fixed epochs.
    # We'll reuse train_run but with val set = train set (just for early stopping? no).
    # Instead, we'll train on full data for a fixed number of epochs (e.g., 30) without early stopping.
    # But the rules say we choose settings on tuning split, then train on all of train.
    # So we train on all data with the same hyperparameters and a fixed seed.
    # We'll do a fresh training on full data with seed=SEED.
    emb, W1, b1, W2, b2 = init_params(V, d, best_E, best_H, C, final_rng)
    params = [emb, W1, b1, W2, b2]
    states = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X.shape[0]
    t = 0
    for epoch in range(30):  # fixed epochs for final training
        order = final_rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            flat_emb, h_pre, h, logits = forward(emb, W1, b1, W2, b2, Xb)
            dW1, db1, dW2, db2, demb_flat = loss_and_grad(flat_emb, h_pre, h, logits, yb, W1, W2, L2)
            demb = np.zeros_like(emb)
            B, d_ = Xb.shape
            for j in range(d_):
                np.add.at(demb, Xb[:, j], demb_flat[:, j * best_E:(j + 1) * best_E])
            grads = [demb, dW1, db1, dW2, db2]
            t += 1
            adam_update(params, grads, states, t, LR)
    emb, W1, b1, W2, b2 = params
    # Write weights
    magic = 0x454D4244  # 'EMBD'
    out = struct.pack("<5i", magic, d, best_E, best_H, C)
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
/* label-embed-mlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte class index. */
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 20L
        + 4L * (256L * E)               // emb
        + 4L * (d * E * H)              // W1
        + 4L * H                        // b1
        + 4L * (H * C)                  // W2
        + 4L * C;                       // b2
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + 256L * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // hidden = b1
        for (int h = 0; h < H; h++) hidden[h] = b1[h];
        // accumulate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * E;
            for (int h = 0; h < H; h++) {
                float sum = 0.0f;
                for (int e_idx = 0; e_idx < E; e_idx++) {
                    sum += e[e_idx] * W1[((long)j * E + e_idx) * H + h];
                }
                hidden[h] += sum;
            }
        }
        // ReLU
        for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;
        // logits = b2
        for (int c = 0; c < C; c++) logits[c] = b2[c];
        // logits += hidden * W2
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            if (hv == 0.0f) continue;
            for (int c = 0; c < C; c++) {
                logits[c] += hv * W2[(long)h * C + c];
            }
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```