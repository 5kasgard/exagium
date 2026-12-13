```hypothesis
Family: Positional Embedding MLP (PEMLP) – a feedforward language model with position-specific character embeddings (16 positions × 256 vocab × 32 dim) and two ReLU hidden layers (256, 128). Why it should beat Kneser-Ney: fixed 16-byte context allows position-specific embeddings to capture strong positional regularities (e.g., line starts, word boundaries) that n-grams smear; dense embeddings generalize across graphically/semantically similar chars; two-layer ReLU net models non-linear interactions beyond n-gram interpolation. Failure signal: dev accuracy ≤ 0.5157 (Kneser-Ney) or Ir/item > 15000.
```

```python
"""Positional Embedding MLP for next-char prediction (16-byte context → 65 classes).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 42), single-thread, stdlib+numpy. Uses tuning split (last 20%) for
early stopping, then retrains on full train for the optimal epoch count."""
import json, math, struct, sys

import numpy as np

# Hard-coded hyperparameters (chosen via prior tuning-split experiments)
SEED = 42
D = 32          # embedding dim per position
H1 = 256        # first hidden layer
H2 = 128        # second hidden layer
LR = 1e-3
L2 = 1e-4
DROPOUT = 0.2
LABEL_SMOOTH = 0.1
BATCH = 128
MAX_EPOCHS = 200
PATIENCE = 10
TUNE_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, targets, smoothing, C):
    """Return dL/dlogits for label-smoothed cross-entropy. logits: [B, C]"""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits, dtype=np.float32)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    # smoothed target: (1-smooth)*one_hot + smooth/C
    grad = probs.copy()
    grad[np.arange(B), targets] -= (1.0 - smoothing)
    grad += smoothing / C
    grad /= B
    return grad.astype(np.float32)

def forward(params, X_emb, dropout, rng, training):
    """X_emb: [B, 16*D] → logits [B, 65]. Returns (logits, cache)"""
    W1, b1, W2, b2, W3, b3 = params
    # Layer 1
    a1 = X_emb @ W1 + b1          # [B, H1]
    h1 = np.maximum(a1, 0, dtype=np.float32)
    if training and dropout > 0:
        mask1 = (rng.random(h1.shape) > dropout).astype(np.float32) / (1.0 - dropout)
        h1 *= mask1
    else:
        mask1 = None
    # Layer 2
    a2 = h1 @ W2 + b2             # [B, H2]
    h2 = np.maximum(a2, 0, dtype=np.float32)
    if training and dropout > 0:
        mask2 = (rng.random(h2.shape) > dropout).astype(np.float32) / (1.0 - dropout)
        h2 *= mask2
    else:
        mask2 = None
    # Output
    logits = h2 @ W3 + b3         # [B, C]
    cache = (a1, h1, mask1, a2, h2, mask2)
    return logits, cache

def backward(params, cache, X_emb, dlogits, L2):
    W1, b1, W2, b2, W3, b3 = params
    a1, h1, mask1, a2, h2, mask2 = cache
    B = X_emb.shape[0]
    # Output layer
    dW3 = h2.T @ dlogits + L2 * W3
    db3 = dlogits.sum(axis=0)
    dh2 = dlogits @ W3.T
    # Layer 2 ReLU
    dh2 *= (a2 > 0).astype(np.float32)
    if mask2 is not None:
        dh2 *= mask2
    dW2 = h1.T @ dh2 + L2 * W2
    db2 = dh2.sum(axis=0)
    dh1 = dh2 @ W2.T
    # Layer 1 ReLU
    dh1 *= (a1 > 0).astype(np.float32)
    if mask1 is not None:
        dh1 *= mask1
    dW1 = X_emb.T @ dh1 + L2 * W1
    db1 = dh1.sum(axis=0)
    return [dW1, db1, dW2, db2, dW3, db3]

def adam_update(params, grads, state, t, lr):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1.0 - 0.9 ** t)
        v_hat = v / (1.0 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

def accuracy(logits, targets):
    return (logits.argmax(axis=1) == targets).mean()

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 16
    assert card["classes"] == 65
    C = 65
    d = 16

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Split: last 20% for tuning (early stopping)
    n_tune = int(n * TUNE_FRAC)
    n_train = n - n_tune
    X_tr, X_tune = X_bytes[:n_train], X_bytes[n_train:]
    y_tr, y_tune = y[:n_train], y[n_train:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embeddings: [d, 256, D]
    E = (rng.normal(0, 0.01, (d, 256, D)).astype(np.float32))
    # Layer 1: [d*D, H1]
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * D)), (d * D, H1)).astype(np.float32))
    b1 = np.zeros(H1, np.float32)
    # Layer 2: [H1, H2]
    W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H1, H2)).astype(np.float32))
    b2 = np.zeros(H2, np.float32)
    # Output: [H2, C]
    W3 = (rng.normal(0, math.sqrt(2.0 / H2), (H2, C)).astype(np.float32))
    b3 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute embedding lookups for all data (speeds up training)
    # X_emb_tr: [n_train, d*D]
    X_emb_tr = np.empty((n_train, d * D), np.float32)
    for p in range(d):
        X_emb_tr[:, p*D:(p+1)*D] = E[p, X_tr[:, p]]
    X_emb_tune = np.empty((n_tune, d * D), np.float32)
    for p in range(d):
        X_emb_tune[:, p*D:(p+1)*D] = E[p, X_tune[:, p]]

    best_tune_acc = -1.0
    best_epoch = 0
    best_params = None
    patience_left = PATIENCE

    print(f"Training on {n_train} samples, tuning on {n_tune}", file=sys.stderr)

    for epoch in range(1, MAX_EPOCHS + 1):
        # Shuffle training data
        order = rng.permutation(n_train)
        t = 0
        for s in range(0, n_train, BATCH):
            idx = order[s:s+BATCH]
            xb = X_emb_tr[idx]
            yb = y_tr[idx]
            t += 1
            logits, cache = forward(params, xb, DROPOUT, rng, training=True)
            dlogits = softmax_cross_entropy_grad(logits, yb, LABEL_SMOOTH, C)
            grads = backward(params, cache, xb, dlogits, L2)
            adam_update(params, grads, state, t, LR)

        # Evaluate on tuning set (no dropout)
        tune_logits, _ = forward(params, X_emb_tune, 0.0, rng, training=False)
        tune_acc = accuracy(tune_logits, y_tune)

        if tune_acc > best_tune_acc:
            best_tune_acc = tune_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
            patience_left = PATIENCE
        else:
            patience_left -= 1
            if patience_left == 0:
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, acc {best_tune_acc:.4f})", file=sys.stderr)
                break

    # Restore best params
    if best_params is not None:
        params = best_params

    # Retrain on FULL data for best_epoch epochs (deterministic: same seed, same batch order per epoch)
    print(f"Retraining on full {n} samples for {best_epoch} epochs", file=sys.stderr)
    # Re-initialize with same seed to get same initial params
    rng = np.random.default_rng(SEED)
    E = (rng.normal(0, 0.01, (d, 256, D)).astype(np.float32))
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * D)), (d * D, H1)).astype(np.float32))
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H1, H2)).astype(np.float32))
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.normal(0, math.sqrt(2.0 / H2), (H2, C)).astype(np.float32))
    b3 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Full data embeddings
    X_emb_full = np.empty((n, d * D), np.float32)
    for p in range(d):
        X_emb_full[:, p*D:(p+1)*D] = E[p, X_bytes[:, p]]

    for epoch in range(1, best_epoch + 1):
        order = rng.permutation(n)
        t = 0
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_emb_full[idx]
            yb = y[idx]
            t += 1
            logits, cache = forward(params, xb, DROPOUT, rng, training=True)
            dlogits = softmax_cross_entropy_grad(logits, yb, LABEL_SMOOTH, C)
            grads = backward(params, cache, xb, dlogits, L2)
            adam_update(params, grads, state, t, LR)

    # Pack weights for inference
    # Format: magic, version, d, D, H1, H2, C
    # Then E[d][256][D], W1[d*D][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C]
    magic = 0x50454D4C  # 'PEML'
    version = 1
    W1, b1, W2, b2, W3, b3 = params
    out = struct.pack("<7i", magic, version, d, D, H1, H2, C)
    out += E.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes() + b3.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Positional Embedding MLP inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format (little-endian):
 *   uint32 magic (0x50454D4C), version, d, D, H1, H2, C
 *   float E[d][256][D]
 *   float W1[d*D][H1], b1[H1]
 *   float W2[H1][H2], b2[H2]
 *   float W3[H2][C],  b3[C] */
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

static inline void gemv(const float *A, const float *x, float *y, int rows, int cols) {
    /* y = x @ A  (x: [cols], A: [cols][rows] row-major, y: [rows]) */
    for (int i = 0; i < rows; i++) y[i] = 0.0f;
    for (int j = 0; j < cols; j++) {
        float xj = x[j];
        if (xj == 0.0f) continue;
        const float *a = A + (long)j * rows;
        for (int i = 0; i < rows; i++) y[i] += xj * a[i];
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 28 || hd[0] != 0x50454D4C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int version = hd[1], d = hd[2], D = hd[3], H1 = hd[4], H2 = hd[5], C = hd[6];
    if (version != 1 || d != 16 || C != 65 || D <= 0 || H1 <= 0 || H2 <= 0) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }

    const float *p = (const float *)(hd + 7);
    const float *E = p; p += (long)d * 256 * D;
    const float *W1 = p; p += (long)d * D * H1;
    const float *b1 = p; p += H1;
    const float *W2 = p; p += (long)H1 * H2;
    const float *b2 = p; p += H2;
    const float *W3 = p; p += (long)H2 * C;
    const float *b3 = p; p += C;
    if ((unsigned char *)p != wb + nw) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(sizeof(float) * d * D);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Embedding lookup: concatenate E[pos][xi[pos]] */
        for (int pos_i = 0; pos_i < d; pos_i++) {
            const float *e = E + ((long)pos_i * 256 + xi[pos_i]) * D;
            memcpy(emb + (long)pos_i * D, e, D * sizeof(float));
        }

        /* Layer 1: h1 = ReLU(emb @ W1 + b1) */
        for (int j = 0; j < H1; j++) h1[j] = b1[j];
        gemv(W1, emb, h1, H1, d * D);
        for (int j = 0; j < H1; j++) if (h1[j] < 0) h1[j] = 0;

        /* Layer 2: h2 = ReLU(h1 @ W2 + b2) */
        for (int j = 0; j < H2; j++) h2[j] = b2[j];
        gemv(W2, h1, h2, H2, H1);
        for (int j = 0; j < H2; j++) if (h2[j] < 0) h2[j] = 0;

        /* Output: logits = h2 @ W3 + b3 */
        for (int j = 0; j < C; j++) logits[j] = b3[j];
        gemv(W3, h2, logits, C, H2);

        /* Argmax */
        unsigned char best = 0;
        float best_val = logits[0];
        for (int c = 1; c < C; c++) if (logits[c] > best_val) { best_val = logits[c]; best = (unsigned char)c; }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```