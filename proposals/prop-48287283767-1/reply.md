```hypothesis
We propose a vanilla RNN with learned byte embeddings (family "label-rnn"). The 16-byte context is processed sequentially, allowing the model to capture variable-length dependencies within the fixed window. With embedding size 32 and hidden size 128 (~50k params), it exceeds n-gram capacity while remaining fast to infer. Trained with Adam on the full training set after tuning on the last 20%, it should surpass Kneser-Ney's 0.5157 dev accuracy. If dev accuracy is below 0.50, the model is insufficient.
```

```python
"""Vanilla RNN with byte embeddings for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid for tuning (last 20% of train.in)
GRID = [
    {"D": 32, "H": 64, "lr": 1e-3, "epochs": 15},
    {"D": 32, "H": 128, "lr": 1e-3, "epochs": 15},
    {"D": 64, "H": 64, "lr": 3e-3, "epochs": 15},
    {"D": 64, "H": 128, "lr": 3e-3, "epochs": 15},
]
BATCH = 64
SEED = 1
FINAL_EPOCHS = 50


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(D, H, C, rng):
    # Embedding: 256 x D
    E = rng.uniform(-0.1, 0.1, (256, D)).astype(np.float32)
    # W_xh: D x H, W_hh: H x H
    lim = math.sqrt(6.0 / (D + H))
    W_xh = rng.uniform(-lim, lim, (D, H)).astype(np.float32)
    lim = math.sqrt(6.0 / (H + H))
    W_hh = rng.uniform(-lim, lim, (H, H)).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    # Output: H x C
    lim = math.sqrt(6.0 / (H + C))
    W_out = rng.uniform(-lim, lim, (H, C)).astype(np.float32)
    b_out = np.zeros(C, np.float32)
    return [E, W_xh, W_hh, b_h, W_out, b_out]


def forward(X_batch, params):
    """X_batch: (batch, 16) uint8. Returns logits (batch, C) and cache for backward."""
    E, W_xh, W_hh, b_h, W_out, b_out = params
    batch = X_batch.shape[0]
    D, H = E.shape[1], W_hh.shape[0]
    emb = E[X_batch]                 # (batch, 16, D)
    h = np.zeros((batch, H), np.float32)
    h_list = [h.copy()]
    a_list = []
    for t in range(16):
        x_t = emb[:, t, :]           # (batch, D)
        a = x_t @ W_xh + h @ W_hh + b_h
        h = np.tanh(a)
        h_list.append(h.copy())
        a_list.append(a)
    logits = h @ W_out + b_out
    cache = (emb, h_list, a_list, X_batch)
    return logits, cache


def backward(cache, y_batch, params):
    emb, h_list, a_list, X_batch = cache
    E, W_xh, W_hh, b_h, W_out, b_out = params
    batch = X_batch.shape[0]
    D, H = E.shape[1], W_hh.shape[0]
    C = W_out.shape[1]

    # dlogits = softmax - one_hot
    logits = h_list[-1] @ W_out + b_out
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(batch), y_batch] -= 1.0
    dlogits = probs.astype(np.float32) / batch

    # Output layer gradients
    dW_out = h_list[-1].T @ dlogits
    db_out = dlogits.sum(axis=0)

    dh = dlogits @ W_out.T          # (batch, H)

    # Initialize parameter gradients
    dE = np.zeros_like(E)
    dW_xh = np.zeros_like(W_xh)
    dW_hh = np.zeros_like(W_hh)
    db_h = np.zeros_like(b_h)

    # Backprop through time
    for t in reversed(range(16)):
        h_t = h_list[t + 1]
        h_prev = h_list[t]
        a_t = a_list[t]
        x_t = emb[:, t, :]
        dtanh = 1.0 - h_t * h_t
        da = dh * dtanh

        dW_xh += x_t.T @ da
        dW_hh += h_prev.T @ da
        db_h += da.sum(axis=0)

        dh = da @ W_hh.T
        dx_t = da @ W_xh.T

        # Accumulate embedding gradients
        np.add.at(dE, X_batch[:, t], dx_t)

    return [dE, dW_xh, dW_hh, db_h, dW_out, db_out]


def update_params(params, grads, state, lr, t):
    """Adam update. state = (m_list, v_list)"""
    m_list, v_list = state
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = m_list[i], v_list[i]
        m *= beta1; m += (1 - beta1) * g
        v *= beta2; v += (1 - beta2) * g * g
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)


def accuracy(X, y, params):
    n = X.shape[0]
    correct = 0
    for s in range(0, n, BATCH):
        Xb = X[s:s+BATCH]
        yb = y[s:s+BATCH]
        logits, _ = forward(Xb, params)
        pred = logits.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n


def train_model(X_tr, y_tr, X_val, y_val, D, H, C, lr, epochs, seed):
    rng = np.random.default_rng(seed)
    params = init_params(D, H, C, rng)
    n = X_tr.shape[0]
    # Adam state
    m_list = [np.zeros_like(p) for p in params]
    v_list = [np.zeros_like(p) for p in params]
    state = (m_list, v_list)
    t = 0
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits, cache = forward(Xb, params)
            grads = backward(cache, yb, params)
            t += 1
            update_params(params, grads, state, lr, t)
    val_acc = accuracy(X_val, y_val, params)
    return val_acc, params


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Split: last 20% for tuning (validation)
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    # Grid search on validation set
    best_acc = -1.0
    best_params = None
    best_cfg = None
    for i, cfg in enumerate(GRID):
        # Deterministic seed for each config
        cfg_seed = SEED * 1000 + i
        val_acc, params = train_model(X_tr, y_tr, X_val, y_val,
                                      cfg["D"], cfg["H"], C,
                                      cfg["lr"], cfg["epochs"], cfg_seed)
        if val_acc > best_acc:
            best_acc = val_acc
            best_params = params
            best_cfg = cfg
    print(f"Best config: {best_cfg}, val_acc: {best_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best config
    final_seed = SEED * 10000
    rng = np.random.default_rng(final_seed)
    # Re-initialize with best config's architecture but new seed for final training
    params = init_params(best_cfg["D"], best_cfg["H"], C, rng)
    m_list = [np.zeros_like(p) for p in params]
    v_list = [np.zeros_like(p) for p in params]
    state = (m_list, v_list)
    t = 0
    for ep in range(FINAL_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            logits, cache = forward(Xb, params)
            grads = backward(cache, yb, params)
            t += 1
            update_params(params, grads, state, best_cfg["lr"], t)

    # Export weights
    E, W_xh, W_hh, b_h, W_out, b_out = params
    D, H = E.shape[1], W_hh.shape[0]
    magic = 0x314E4E52  # 'RNN1' little-endian
    header = struct.pack("<4i", magic, D, H, C)
    # Flatten all arrays in order (row-major, C-contiguous)
    body = (
        E.astype("<f4").tobytes() +
        W_xh.astype("<f4").tobytes() +
        W_hh.astype("<f4").tobytes() +
        b_h.astype("<f4").tobytes() +
        W_out.astype("<f4").tobytes() +
        b_out.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Vanilla RNN inference for next-character prediction.
 * ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64). */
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
    if (nw < 16 || hd[0] != 0x314E4E52) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 16 +
        (long)256 * D * 4 +
        (long)D * H * 4 +
        (long)H * H * 4 +
        (long)H * 4 +
        (long)H * C * 4 +
        (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *E   = (const float *)(hd + 4);
    const float *W_xh = E + 256 * D;
    const float *W_hh = W_xh + (long)D * H;
    const float *b_h  = W_hh + (long)H * H;
    const float *W_out = b_h + H;
    const float *b_out = W_out + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *a = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *dx = malloc(D * sizeof(float));  // not used in inference, but keep for symmetry

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // Reset hidden state
        memset(h, 0, H * sizeof(float));

        for (int t = 0; t < 16; t++) {
            unsigned char byte = xi[t];
            const float *emb = E + (size_t)byte * D;

            // a = emb @ W_xh + h @ W_hh + b_h
            for (int j = 0; j < H; j++) a[j] = b_h[j];
            for (int d = 0; d < D; d++) {
                float ev = emb[d];
                const float *w = W_xh + (size_t)d * H;
                for (int j = 0; j < H; j++) a[j] += ev * w[j];
            }
            for (int j = 0; j < H; j++) {
                float hv = h[j];
                const float *w = W_hh + (size_t)j * H;
                for (int k2 = 0; k2 < H; k2++) a[k2] += hv * w[k2];
            }
            // h = tanh(a)
            for (int j = 0; j < H; j++) h[j] = tanhf(a[j]);
        }

        // logits = h @ W_out + b_out
        for (int c = 0; c < C; c++) logits[c] = b_out[c];
        for (int j = 0; j < H; j++) {
            float hv = h[j];
            const float *w = W_out + (size_t)j * C;
            for (int c = 0; c < C; c++) logits[c] += hv * w[c];
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```