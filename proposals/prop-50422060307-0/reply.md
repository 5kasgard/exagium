```hypothesis
Family: label-rnn — a tiny Elman RNN with shared byte embeddings (E=8, H=16).  
Why: anomalies are temporal (spike, level shift, frequency change) so sequential modeling should beat per-position linear features.  
Failure: if dev accuracy ≤ label-linear, the RNN adds cost without gain.
```

```python
"""label-rnn: tiny Elman RNN with shared byte embeddings for anomaly detection.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.in.
Exported weights: magic 0x524E4E31, d, E, H, C; then float32 arrays in order:
emb[256][E], W_ih[E][H], W_hh[H][H], b_h[H], W_ho[H][C], b_o[C]."""
import json, math, struct, sys
import numpy as np

# Fixed hyperparameter grid for tuning split
GRID = [
    {"E": 4, "H": 8, "lr": 1e-3, "l2": 1e-4, "epochs": 30},
    {"E": 8, "H": 16, "lr": 1e-3, "l2": 1e-4, "epochs": 30},
    {"E": 8, "H": 32, "lr": 5e-4, "l2": 1e-4, "epochs": 30},
    {"E": 16, "H": 16, "lr": 1e-3, "l2": 1e-4, "epochs": 30},
]
BATCH = 64
SEED = 1
FINAL_EPOCHS = 80  # for full retrain

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(E, H, C, rng):
    # Xavier initialization
    emb = rng.normal(0, math.sqrt(1.0 / E), (256, E)).astype(np.float32)
    W_ih = rng.normal(0, math.sqrt(1.0 / E), (E, H)).astype(np.float32)
    W_hh = rng.normal(0, math.sqrt(1.0 / H), (H, H)).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    W_ho = rng.normal(0, math.sqrt(1.0 / H), (H, C)).astype(np.float32)
    b_o = np.zeros(C, np.float32)
    return [emb, W_ih, W_hh, b_h, W_ho, b_o]

def forward_batch(X_batch, params):
    """X_batch: (B, d) uint8. Returns (logits, hidden_states, embedded) for BPTT."""
    emb, W_ih, W_hh, b_h, W_ho, b_o = params
    B, d = X_batch.shape
    E = emb.shape[1]
    H = W_hh.shape[0]
    # Embedding lookup: (B, d, E)
    embedded = emb[X_batch]  # (B, d, E)
    h = np.zeros((B, H), np.float32)
    hidden_states = np.zeros((B, d, H), np.float32)
    for t in range(d):
        x_t = embedded[:, t, :]  # (B, E)
        h = np.tanh(x_t @ W_ih + h @ W_hh + b_h)
        hidden_states[:, t, :] = h
    logits = h @ W_ho + b_o  # (B, C)
    return logits, hidden_states, embedded

def loss_and_grads(X_batch, y_batch, params, l2):
    """Returns loss, grads for each param."""
    emb, W_ih, W_hh, b_h, W_ho, b_o = params
    B, d = X_batch.shape
    E = emb.shape[1]
    H = W_hh.shape[0]
    C = W_ho.shape[1]

    logits, hidden_states, embedded = forward_batch(X_batch, params)
    # Softmax cross-entropy
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
    # L2 regularization
    for p in params:
        loss += 0.5 * l2 * (p * p).sum()

    # Gradient on logits
    d_logits = probs.copy()
    d_logits[np.arange(B), y_batch] -= 1.0
    d_logits /= B

    # Output layer grads
    h_T = hidden_states[:, -1, :]  # (B, H)
    d_W_ho = h_T.T @ d_logits + l2 * W_ho
    d_b_o = d_logits.sum(axis=0)
    d_h = d_logits @ W_ho.T  # (B, H)

    # Initialize grads
    d_emb = np.zeros_like(emb)
    d_W_ih = np.zeros_like(W_ih)
    d_W_hh = np.zeros_like(W_hh)
    d_b_h = np.zeros_like(b_h)

    # Backprop through time
    for t in reversed(range(d)):
        h_t = hidden_states[:, t, :]
        h_prev = hidden_states[:, t-1, :] if t > 0 else np.zeros((B, H), np.float32)
        x_t = embedded[:, t, :]  # (B, E)
        # tanh derivative
        d_h_raw = d_h * (1.0 - h_t * h_t)  # (B, H)
        # Accumulate grads
        d_W_ih += x_t.T @ d_h_raw
        d_W_hh += h_prev.T @ d_h_raw
        d_b_h += d_h_raw.sum(axis=0)
        # Embedding grads: scatter-add
        np.add.at(d_emb, X_batch[:, t], d_h_raw @ W_ih.T)
        # Propagate to previous hidden
        d_h = d_h_raw @ W_hh.T

    d_W_ih += l2 * W_ih
    d_W_hh += l2 * W_hh
    return loss, [d_emb, d_W_ih, d_W_hh, d_b_h, d_W_ho, d_b_o]

def train_model(X_train, y_train, X_val, y_val, config, rng):
    """Train on X_train, evaluate on X_val, return (val_acc, params)."""
    E, H, lr, l2, epochs = config["E"], config["H"], config["lr"], config["l2"], config["epochs"]
    C = 2
    params = init_params(E, H, C, rng)
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    n = len(X_train)
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_train[idx], y_train[idx]
            loss, grads = loss_and_grads(Xb, yb, params, l2)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    # Validation accuracy
    val_logits, _, _ = forward_batch(X_val, params)
    val_pred = val_logits.argmax(axis=1)
    val_acc = (val_pred == y_val).mean()
    return val_acc, params

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # Load all training data
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_all = len(X_all)
    # Split: last 20% for tuning
    split = int(0.8 * n_all)
    X_train, y_train = X_all[:split], y_all[:split]
    X_val, y_val = X_all[split:], y_all[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_config = None
    best_params = None
    for config in GRID:
        # Use a deterministic sub-seed for each config
        sub_rng = np.random.default_rng(SEED + hash(str(config)) % 2**32)
        acc, params = train_model(X_train, y_train, X_val, y_val, config, sub_rng)
        if acc > best_acc:
            best_acc = acc
            best_config = config
            best_params = params

    print(f"Best config: {best_config}, val_acc={best_acc:.4f}", file=sys.stderr)
    # Retrain on all data with best config
    final_rng = np.random.default_rng(SEED + 12345)
    _, final_params = train_model(X_all, y_all, X_val, y_val, best_config, final_rng)
    # Train a bit more on all data (using same function but with more epochs)
    # We'll just continue training for FINAL_EPOCHS - best_config["epochs"] more epochs
    # But train_model does fixed epochs; we can call again with more epochs.
    # Simpler: retrain from scratch on all data with FINAL_EPOCHS.
    final_params = init_params(best_config["E"], best_config["H"], C, final_rng)
    m = [np.zeros_like(p) for p in final_params]
    v = [np.zeros_like(p) for p in final_params]
    t = 0
    n = len(X_all)
    for epoch in range(FINAL_EPOCHS):
        order = final_rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_all[idx], y_all[idx]
            loss, grads = loss_and_grads(Xb, yb, final_params, best_config["l2"])
            t += 1
            for i, (p, g) in enumerate(zip(final_params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= best_config["lr"] * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    emb, W_ih, W_hh, b_h, W_ho, b_o = final_params
    E, H = best_config["E"], best_config["H"]
    magic = 0x524E4E31  # 'RNN1'
    header = struct.pack("<5i", magic, d, E, H, C)
    body = (emb.astype("<f4").tobytes() +
            W_ih.astype("<f4").tobytes() +
            W_hh.astype("<f4").tobytes() +
            b_h.astype("<f4").tobytes() +
            W_ho.astype("<f4").tobytes() +
            b_o.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1).
 * Weights format: magic 0x524E4E31, d, E, H, C (int32 each), then float32 arrays:
 * emb[256][E], W_ih[E][H], W_hh[H][H], b_h[H], W_ho[H][C], b_o[C]. */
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
    if (nw < 20 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C != 2 || d != 64 || E <= 0 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    // Expected weight size: 5*4 + 4*(256*E + E*H + H*H + H + H*C + C)
    long expected = 20 + 4L * (256L*E + (long)E*H + (long)H*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W_ih = emb + 256L * E;
    const float *W_hh = W_ih + (long)E * H;
    const float *b_h  = W_hh + (long)H * H;
    const float *W_ho = b_h + H;
    const float *b_o  = W_ho + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Reset hidden state
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            const float *e = emb + (long)xi[t] * E;
            // h_new = tanh(e * W_ih + h * W_hh + b_h)
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k_ = 0; k_ < E; k_++) sum += e[k_] * W_ih[(long)k_ * H + j];
                for (int k_ = 0; k_ < H; k_++) sum += h[k_] * W_hh[(long)k_ * H + j];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b_o[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_ho[(long)j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(h); free(h_new); free(logits);
    return 0;
}
```