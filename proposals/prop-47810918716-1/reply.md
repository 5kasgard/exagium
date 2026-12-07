```hypothesis
A character embedding model with positional encodings and a single ReLU hidden layer.  
By learning distributed representations of the 65 characters, it captures similarity (e.g. vowels, punctuation) that n-grams miss, while positional embeddings model the fixed 16-byte context structure.  
If dev accuracy ≤ 0.5157 (the Kneser-Ney baseline) the hypothesis fails — the task needs either longer context or deeper architecture.
```

```python
"""Character embedding + positional MLP for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Tuning grid (chosen on last 20% of train.in)
EMBED_SIZES = [32, 64, 128]
HIDDEN_SIZES = [0, 128, 256]          # 0 = linear
LRS = [1e-3, 3e-3]
L2S = [1e-4, 1e-5]
SEED = 1
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_mapping(class_chars):
    """byte value -> class index (0..C-1), 255 for unknown."""
    mp = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        mp[ord(ch)] = idx
    return mp


def map_contexts(ctx_bytes, mapping):
    """ctx_bytes: (N, 16) uint8 -> (N, 16) int32 class indices."""
    return mapping[ctx_bytes].astype(np.int32)


def init_params(rng, d, E, H, C):
    """Return list of parameter arrays and matching Adam state."""
    params = []
    # character embeddings: C x E
    W_emb = (rng.normal(0, 0.02, (C, E))).astype(np.float32)
    params.append(W_emb)
    # positional embeddings: d x E
    W_pos = (rng.normal(0, 0.02, (d, E))).astype(np.float32)
    params.append(W_pos)
    if H:
        # hidden layer: (d*E) -> H
        W1 = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H))).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        params.append(W1); params.append(b1)
        # output layer: H -> C
        W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params.append(W2); params.append(b2)
    else:
        # linear: (d*E) -> C
        W = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, C))).astype(np.float32)
        b = np.zeros(C, np.float32)
        params.append(W); params.append(b)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    return params, state


def forward(params, X_idx, d, E, H, C):
    """X_idx: (N, d) int32 class indices. Returns logits (N, C)."""
    W_emb, W_pos = params[0], params[1]
    # (N, d, E)
    emb = W_emb[X_idx] + W_pos[np.newaxis, :, :]
    flat = emb.reshape(X_idx.shape[0], d * E)
    if H:
        W1, b1, W2, b2 = params[2], params[3], params[4], params[5]
        h = flat @ W1 + b1
        h = np.maximum(h, 0, dtype=np.float32)
        logits = h @ W2 + b2
    else:
        W, b = params[2], params[3]
        logits = flat @ W + b
    return logits


def softmax_cross_entropy_grad(logits, y):
    """Return gradient of loss w.r.t logits, shape (N, C)."""
    N = logits.shape[0]
    max_log = logits.max(axis=1, keepdims=True)
    exp = np.exp(logits - max_log)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return (probs / N).astype(np.float32)


def backward(params, X_idx, grad_logits, d, E, H, C, L2):
    """Compute gradients for all params. Returns list matching params order."""
    W_emb, W_pos = params[0], params[1]
    N = X_idx.shape[0]
    # gradient w.r.t flat embeddings (N, d*E)
    if H:
        W1, b1, W2, b2 = params[2], params[3], params[4], params[5]
        h = np.maximum((W_emb[X_idx] + W_pos[np.newaxis, :, :]).reshape(N, d * E) @ W1 + b1, 0)
        grad_h = grad_logits @ W2.T
        grad_h[h == 0] = 0
        grad_W1 = ((W_emb[X_idx] + W_pos[np.newaxis, :, :]).reshape(N, d * E)).T @ grad_h + L2 * W1
        grad_b1 = grad_h.sum(0)
        grad_W2 = h.T @ grad_logits + L2 * W2
        grad_b2 = grad_logits.sum(0)
        grad_flat = grad_h @ W1.T
    else:
        W, b = params[2], params[3]
        grad_W = ((W_emb[X_idx] + W_pos[np.newaxis, :, :]).reshape(N, d * E)).T @ grad_logits + L2 * W
        grad_b = grad_logits.sum(0)
        grad_flat = grad_logits @ W.T
    # grad_flat: (N, d*E) -> reshape to (N, d, E)
    grad_emb = grad_flat.reshape(N, d, E)
    # accumulate gradients for W_emb and W_pos
    grad_W_emb = np.zeros_like(W_emb)
    np.add.at(grad_W_emb, X_idx, grad_emb)
    grad_W_pos = grad_emb.sum(0)
    if H:
        return [grad_W_emb, grad_W_pos, grad_W1, grad_b1, grad_W2, grad_b2]
    else:
        return [grad_W_emb, grad_W_pos, grad_W, grad_b]


def evaluate(params, X_idx, y, d, E, H, C):
    logits = forward(params, X_idx, d, E, H, C)
    pred = logits.argmax(1)
    return (pred == y).mean()


def train_loop(params, state, X_tr, y_tr, X_val, y_val, d, E, H, C, lr, L2, rng):
    n = X_tr.shape[0]
    steps_per_epoch = math.ceil(n / BATCH)
    max_steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n)) * steps_per_epoch
    t = 0
    best_acc = -1.0
    best_params = None
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits = forward(params, Xb, d, E, H, C)
            grad_logits = softmax_cross_entropy_grad(logits, yb)
            grads = backward(params, Xb, grad_logits, d, E, H, C, L2)
            t += 1
            # Adam update
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation
        acc = evaluate(params, X_val, y_val, d, E, H, C)
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]
    return best_acc, best_params


def save_weights(path, mapping, params, d, E, H, C):
    """Write binary weights file."""
    magic = 0x4E454D42  # 'B','M','E','N' little-endian
    header = struct.pack("<5I", magic, d, E, H, C)
    out = bytearray(header)
    for p in params:
        out += p.astype("<f4").tobytes()
    out += mapping.tobytes()  # 256 bytes
    open(path, "wb").write(out)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    class_chars = card["class_chars"]
    mapping = build_mapping(class_chars)

    # Load data
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X_idx = map_contexts(X_raw, mapping)

    # Split: last 20% for tuning
    n = X_idx.shape[0]
    split = n - n // 5
    X_tr, y_tr = X_idx[:split], y[:split]
    X_val, y_val = X_idx[split:], y[split:]

    rng = np.random.default_rng(SEED)

    # Grid search
    best_score = -1.0
    best_cfg = None
    best_params = None
    for E in EMBED_SIZES:
        for H in HIDDEN_SIZES:
            for lr in LRS:
                for L2 in L2S:
                    params, state = init_params(rng, d, E, H, C)
                    score, tuned = train_loop(params, state, X_tr, y_tr, X_val, y_val,
                                              d, E, H, C, lr, L2, rng)
                    if score > best_score:
                        best_score = score
                        best_cfg = (E, H, lr, L2)
                        best_params = tuned
                    print(f"E={E} H={H} lr={lr} L2={L2} val_acc={score:.4f}", flush=True)

    print(f"Best config: E={best_cfg[0]} H={best_cfg[1]} lr={best_cfg[2]} L2={best_cfg[3]} val_acc={best_score:.4f}")

    # Retrain on all data with best config
    E, H, lr, L2 = best_cfg
    params, state = init_params(rng, d, E, H, C)
    # copy best_params as initialization (optional, but we retrain from scratch for reproducibility)
    # Actually, we should retrain from scratch on all data with the same hyperparameters.
    # We'll just run train_loop on full data (no validation) for the same number of epochs.
    # But the rules say: choose settings on tuning split, then train on all of train.
    # So we retrain on all data with the same hyperparameters.
    # We'll reuse the same training loop but without validation.
    # For simplicity, we'll just continue training on the full dataset for the same number of epochs.
    # However, the train_loop above uses early stopping on validation. We'll do a final training on all data.
    # We'll implement a simple training on all data for the same number of epochs as the best run.
    # Since we don't track epochs, we'll just train for min(MAX_EPOCHS, ceil(SAMPLES/n)) epochs on full data.
    n_full = X_idx.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_full))
    for epoch in range(max_epochs):
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_idx[idx], y[idx]
            logits = forward(params, Xb, d, E, H, C)
            grad_logits = softmax_cross_entropy_grad(logits, yb)
            grads = backward(params, Xb, grad_logits, d, E, H, C, L2)
            # Adam update (same as before but need step counter)
            # We'll keep a separate step counter for final training.
            pass  # We'll reimplement a compact final training below.

    # Simpler: re-run train_loop on full data with a dummy validation (same as train) and no early stopping.
    # But we must be deterministic and match the exact same number of updates.
    # Let's just do a fixed number of epochs on full data.
    t = 0
    for epoch in range(max_epochs):
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_idx[idx], y[idx]
            logits = forward(params, Xb, d, E, H, C)
            grad_logits = softmax_cross_entropy_grad(logits, yb)
            grads = backward(params, Xb, grad_logits, d, E, H, C, L2)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    save_weights(sys.argv[4], mapping, params, d, E, H, C)


if __name__ == "__main__":
    main()
```

```c
/* Character embedding + positional MLP inference.
 * ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }

    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x4E454D42) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H < 0) { fprintf(stderr, "bad dims\n"); return 3; }

    float *p = (float *)(hd + 5);
    float *W_emb = p; p += 65 * E;
    float *W_pos = p; p += 16 * E;
    float *W1 = NULL, *b1 = NULL, *W2 = NULL, *b2 = NULL, *W = NULL, *b = NULL;
    if (H) {
        W1 = p; p += (16 * E) * H;
        b1 = p; p += H;
        W2 = p; p += H * 65;
        b2 = p; p += 65;
    } else {
        W = p; p += (16 * E) * 65;
        b = p; p += 65;
    }
    unsigned char *byte_to_class = (unsigned char *)p;
    long expected = 20 + 4L * (65*E + 16*E + (H ? (16L*E*H + H + H*65 + 65) : (16L*E*65 + 65))) + 256;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_buf = malloc(16 * E * sizeof(float));
    float *hidden = H ? malloc(H * sizeof(float)) : NULL;
    float *logits = malloc(65 * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // Build embedded sequence: emb_buf[t*E + e] = W_emb[class]*E + e] + W_pos[t*E + e]
        for (int t = 0; t < 16; t++) {
            unsigned char cls = byte_to_class[xi[t]];
            if (cls == 255) cls = 0; // unknown -> class 0 (newline)
            const float *emb = W_emb + cls * E;
            const float *pos_emb = W_pos + t * E;
            float *out = emb_buf + t * E;
            for (int e = 0; e < E; e++) out[e] = emb[e] + pos_emb[e];
        }

        if (H) {
            // hidden = ReLU(emb_buf @ W1 + b1)
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int e = 0; e < 16 * E; e++) sum += emb_buf[e] * W1[e * H + h];
                hidden[h] = sum > 0 ? sum : 0;
            }
            // logits = hidden @ W2 + b2
            for (int c = 0; c < 65; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * 65 + c];
                logits[c] = sum;
            }
        } else {
            // logits = emb_buf @ W + b
            for (int c = 0; c < 65; c++) {
                float sum = b[c];
                for (int e = 0; e < 16 * E; e++) sum += emb_buf[e] * W[e * 65 + c];
                logits[c] = sum;
            }
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < 65; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```