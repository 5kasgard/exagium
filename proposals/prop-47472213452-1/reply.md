```hypothesis
We propose a neural n-gram model with shared token/positional embeddings and one ReLU hidden layer. Dense embeddings capture similarity between characters, and the hidden layer models interactions across the 16-byte context. This should surpass Kneser-Ney (0.5157) by learning distributed representations that generalize better on the small Tiny Shakespeare dataset. If dev accuracy stays ≤0.52, the embedding approach fails to beat the n-gram baseline.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters
SEED = 1
D = 64          # embedding dimension
H = 128         # hidden layer size
BATCH = 64
LR = 3e-3
L2 = 1e-4
MAX_EPOCHS = 100
PATIENCE = 5
TUNE_FRAC = 0.2

# Hardcoded class characters from the card (order matters)
CLASS_CHARS = [
    "\n", " ", "!", "$", "&", "'", ",", "-", ".", "3",
    ":", ";", "?", "A", "B", "C", "D", "E", "F", "G",
    "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q",
    "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "a",
    "b", "c", "d", "e", "f", "g", "h", "i", "j", "k",
    "l", "m", "n", "o", "p", "q", "r", "s", "t", "u",
    "v", "w", "x", "y", "z"
]
V = len(CLASS_CHARS)          # 65
K = 16                        # context length (fixed by task)
BYTE_TO_IDX = {ord(ch): i for i, ch in enumerate(CLASS_CHARS)}


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def to_indices(byte_seq):
    """Convert a bytes object of length K to array of indices."""
    return np.array([BYTE_TO_IDX[b] for b in byte_seq], dtype=np.int32)


def softmax_cross_entropy(logits, targets):
    """logits: (B, V), targets: (B,) int. Returns loss, probs, and gradient wrt logits."""
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(targets)), targets] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(len(targets)), targets] -= 1.0
    grad /= len(targets)
    return loss, probs, grad


def forward(X_idx, params):
    """X_idx: (B, K) int indices. Returns logits (B, V) and cache for backward."""
    token_emb, pos_emb, W1, b1, W2, b2 = params
    B = X_idx.shape[0]
    # Embedding lookup: (B, K, D)
    tok = token_emb[X_idx]                     # (B, K, D)
    pos = pos_emb[np.newaxis, :, :]            # (1, K, D)
    x = (tok + pos).reshape(B, K * D)          # (B, K*D)
    h_pre = x @ W1 + b1                        # (B, H)
    h = np.maximum(h_pre, 0)                   # ReLU
    logits = h @ W2 + b2                       # (B, V)
    cache = (x, h_pre, h, tok, pos)
    return logits, cache


def backward(cache, grad_logits, params, X_idx):
    """Compute gradients for all parameters. Returns list of grads in same order as params."""
    x, h_pre, h, tok, pos = cache
    B = X_idx.shape[0]
    token_emb, pos_emb, W1, b1, W2, b2 = params

    # Output layer gradients
    grad_W2 = h.T @ grad_logits                # (H, V)
    grad_b2 = grad_logits.sum(axis=0)          # (V,)
    grad_h = grad_logits @ W2.T                # (B, H)

    # ReLU gradient
    grad_h_pre = grad_h * (h_pre > 0)          # (B, H)

    # Hidden layer gradients
    grad_W1 = x.T @ grad_h_pre                 # (K*D, H)
    grad_b1 = grad_h_pre.sum(axis=0)           # (H,)
    grad_x = grad_h_pre @ W1.T                 # (B, K*D)
    grad_x = grad_x.reshape(B, K, D)           # (B, K, D)

    # Embedding gradients (token and positional)
    grad_token_emb = np.zeros_like(token_emb)  # (V, D)
    grad_pos_emb = np.zeros_like(pos_emb)      # (K, D)
    np.add.at(grad_token_emb, X_idx, grad_x)   # accumulate over batch and positions
    grad_pos_emb += grad_x.sum(axis=0)         # sum over batch

    # L2 regularization gradients
    grad_W2 += L2 * W2
    grad_W1 += L2 * W1
    # no L2 on embeddings and biases for simplicity

    return [grad_token_emb, grad_pos_emb, grad_W1, grad_b1, grad_W2, grad_b2]


def init_params(rng):
    """Initialize all parameters with Xavier/Glorot scaling."""
    # token embeddings: (V, D)
    token_emb = rng.normal(0, 1.0 / math.sqrt(D), size=(V, D)).astype(np.float32)
    # positional embeddings: (K, D)
    pos_emb = rng.normal(0, 1.0 / math.sqrt(D), size=(K, D)).astype(np.float32)
    # hidden layer: (K*D, H)
    W1 = rng.normal(0, math.sqrt(2.0 / (K * D)), size=(K * D, H)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    # output layer: (H, V)
    W2 = rng.normal(0, math.sqrt(2.0 / H), size=(H, V)).astype(np.float32)
    b2 = np.zeros(V, dtype=np.float32)
    return [token_emb, pos_emb, W1, b1, W2, b2]


def adam_step(params, grads, state, t, lr=LR):
    """Update params in-place with Adam. state = [(m, v), ...]"""
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= beta1; m += (1 - beta1) * g
        v *= beta2; v += (1 - beta2) * g * g
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)


def evaluate(X_idx, y, params):
    logits, _ = forward(X_idx, params)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def train_loop(X_train, y_train, X_tune, y_tune, params, rng):
    n = X_train.shape[0]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    best_acc, best_epoch, best_params = -1, 0, None
    t = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_train[idx], y_train[idx]
            logits, cache = forward(Xb, params)
            loss, _, grad_logits = softmax_cross_entropy(logits, yb)
            grads = backward(cache, grad_logits, params, Xb)
            t += 1
            adam_step(params, grads, state, t)
        # evaluate on tuning set
        acc = evaluate(X_tune, y_tune, params)
        if acc > best_acc:
            best_acc, best_epoch = acc, epoch
            best_params = [p.copy() for p in params]
        elif epoch - best_epoch >= PATIENCE:
            break
    return best_params, best_epoch


def main():
    # Load card (only to verify constants)
    with open(sys.argv[1]) as f:
        card = json.load(f)
    assert card["input"]["bytes"] == K
    assert card["classes"] == V

    # Load data
    X_bytes = records(sys.argv[2])          # list of 16-byte sequences
    y_bytes = records(sys.argv[3])          # list of 1-byte labels
    N = len(X_bytes)
    assert len(y_bytes) == N and all(len(x) == K for x in X_bytes) and all(len(y) == 1 for y in y_bytes)

    # Convert to indices
    X_idx = np.array([to_indices(x) for x in X_bytes], dtype=np.int32)  # (N, K)
    y_idx = np.array([BYTE_TO_IDX[y[0]] for y in y_bytes], dtype=np.int32)  # (N,)

    # Split: last 20% for tuning
    split = int(N * (1 - TUNE_FRAC))
    X_tr, X_tu = X_idx[:split], X_idx[split:]
    y_tr, y_tu = y_idx[:split], y_idx[split:]

    rng = np.random.default_rng(SEED)
    params = init_params(rng)

    # Train with early stopping on tuning split
    best_params, best_epoch = train_loop(X_tr, y_tr, X_tu, y_tu, params, rng)

    # Retrain on full data for best_epoch epochs
    params = init_params(rng)               # re-initialize
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(1, best_epoch + 1):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_idx[idx], y_idx[idx]
            logits, cache = forward(Xb, params)
            _, _, grad_logits = softmax_cross_entropy(logits, yb)
            grads = backward(cache, grad_logits, params, Xb)
            t += 1
            adam_step(params, grads, state, t)

    # Pack weights: magic, K, D, H, V; then token_emb, pos_emb, W1, b1, W2, b2 (all float32 little-endian)
    token_emb, pos_emb, W1, b1, W2, b2 = best_params
    magic = 0x454D4231  # 'EMB1'
    header = struct.pack("<5i", magic, K, D, H, V)
    body = (token_emb.astype("<f4").tobytes() +
            pos_emb.astype("<f4").tobytes() +
            W1.astype("<f4").tobytes() +
            b1.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() +
            b2.astype("<f4").tobytes())
    with open(sys.argv[4], "wb") as f:
        f.write(header + body)


if __name__ == "__main__":
    main()
```

```c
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

/* Hardcoded class characters (same order as training) */
static const char *CLASS_CHARS[] = {
    "\n", " ", "!", "$", "&", "'", ",", "-", ".", "3",
    ":", ";", "?", "A", "B", "C", "D", "E", "F", "G",
    "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q",
    "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "a",
    "b", "c", "d", "e", "f", "g", "h", "i", "j", "k",
    "l", "m", "n", "o", "p", "q", "r", "s", "t", "u",
    "v", "w", "x", "y", "z"
};
#define V 65
#define K 16

/* Build byte->index mapping (0..64, -1 for unknown) */
static int8_t BYTE_TO_IDX[256];
static void build_mapping() {
    for (int i = 0; i < 256; i++) BYTE_TO_IDX[i] = -1;
    for (int i = 0; i < V; i++) {
        unsigned char c = (unsigned char)CLASS_CHARS[i][0];
        BYTE_TO_IDX[c] = i;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    build_mapping();

    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int k = hd[1], d = hd[2], h = hd[3], v = hd[4];
    if (k != K || v != V) { fprintf(stderr, "weights dimension mismatch\n"); return 3; }

    /* Expected weight sizes:
       token_emb: V*d, pos_emb: K*d, W1: (K*d)*h, b1: h, W2: h*v, b2: v */
    size_t expected = 20 +
        (size_t)V * d * 4 +
        (size_t)K * d * 4 +
        (size_t)K * d * h * 4 +
        (size_t)h * 4 +
        (size_t)h * v * 4 +
        (size_t)v * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *token_emb = p; p += V * d;
    const float *pos_emb   = p; p += K * d;
    const float *W1        = p; p += (size_t)K * d * h;
    const float *b1        = p; p += h;
    const float *W2        = p; p += (size_t)h * v;
    const float *b2        = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * (K * d));
    float *h_pre  = malloc(sizeof(float) * h);
    float *h_act  = malloc(sizeof(float) * h);
    float *logits = malloc(sizeof(float) * V);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != K) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, K); return 3; }

        /* Embedding lookup + positional addition */
        for (int t = 0; t < K; t++) {
            int idx = BYTE_TO_IDX[xi[t]];
            if (idx < 0) { fprintf(stderr, "unknown byte %d at pos %d\n", xi[t], t); return 3; }
            const float *te = token_emb + (size_t)idx * d;
            const float *pe = pos_emb   + (size_t)t * d;
            float *dst = hidden + t * d;
            for (int j = 0; j < d; j++) dst[j] = te[j] + pe[j];
        }

        /* Hidden layer: h_pre = hidden @ W1 + b1 */
        for (int u = 0; u < h; u++) {
            float sum = b1[u];
            for (int j = 0; j < K * d; j++) sum += hidden[j] * W1[(size_t)j * h + u];
            h_pre[u] = sum;
            h_act[u] = sum > 0.0f ? sum : 0.0f;   // ReLU
        }

        /* Output layer: logits = h_act @ W2 + b2 */
        for (int c = 0; c < V; c++) {
            float sum = b2[c];
            for (int u = 0; u < h; u++) sum += h_act[u] * W2[(size_t)u * V + c];
            logits[c] = sum;
        }

        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < V; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(hidden); free(h_pre); free(h_act); free(logits);
    return 0;
}
```