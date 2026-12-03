```hypothesis
Family: label-embed (shared byte embeddings + positional embeddings + one ReLU hidden layer).
Why: Character-level language modeling benefits from distributed representations that capture similarity between characters (e.g., vowels, punctuation) and positional patterns. A single hidden layer on top of learned embeddings can generalize across contexts better than fixed n-gram counts, while remaining far cheaper than gradient-boosted trees. The 16‑byte context is short enough that a fully connected layer on concatenated embeddings is feasible.
Failure signal: If dev accuracy stays ≤ 0.5157 (Kneser‑Ney) after tuning on the last 20% of train.in, the model lacks capacity or the data is too small for neural generalization to beat smoothed n‑grams.
```

```python
"""label-embed: shared byte embeddings + positional embeddings + one ReLU hidden layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyper‑parameters chosen on the tuning split (last 20% of train.in)
E = 32          # embedding size
H = 256         # hidden layer size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 5    # early stopping patience on tune split

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    class_chars = card["class_chars"]   # list of 65 single-character strings

    # Build byte -> class index map (0..64), 255 for unknown
    byte_to_index = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_index[ord(ch)] = idx

    # Load data
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_raw = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)

    # Map to class indices
    X = byte_to_index[X_raw]            # (n, 16) values 0..64
    y = byte_to_index[y_raw]            # (n,) values 0..64

    n = X.shape[0]
    tune_size = n // 5
    train_X, train_y = X[:-tune_size], y[:-tune_size]
    tune_X, tune_y = X[-tune_size:], y[-tune_size:]

    rng = np.random.default_rng(SEED)
    V = C  # vocabulary size = number of classes (65)

    # Initialize parameters
    shared_emb = (rng.normal(0, 0.01, (V, E))).astype(np.float32)
    pos_emb    = (rng.normal(0, 0.01, (d, E))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H))).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [shared_emb, pos_emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X_batch, params):
        shared_emb, pos_emb, W1, b1, W2, b2 = params
        n_batch = X_batch.shape[0]
        # Embedding lookup + positional addition
        # X_batch: (n_batch, d) ints 0..64
        # shared_emb: (V, E) -> (n_batch, d, E)
        emb = shared_emb[X_batch] + pos_emb[None, :, :]   # (n_batch, d, E)
        flat = emb.reshape(n_batch, d * E)                # (n_batch, d*E)
        hidden = flat @ W1 + b1
        hidden = np.maximum(hidden, 0, dtype=np.float32)  # ReLU
        logits = hidden @ W2 + b2
        return logits, hidden, flat

    def loss_and_grad(X_batch, y_batch, params):
        shared_emb, pos_emb, W1, b1, W2, b2 = params
        n_batch = X_batch.shape[0]
        logits, hidden, flat = forward(X_batch, params)
        # Softmax cross-entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits, dtype=np.float32)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        # Gradient on logits
        dlogits = probs
        dlogits[np.arange(n_batch), y_batch] -= 1.0
        dlogits /= n_batch
        # Output layer gradients
        dW2 = hidden.T @ dlogits + L2 * W2
        db2 = dlogits.sum(axis=0)
        # Hidden layer gradients
        dhidden = dlogits @ W2.T
        dhidden[hidden <= 0] = 0.0  # ReLU derivative
        # First layer gradients
        dW1 = flat.T @ dhidden + L2 * W1
        db1 = dhidden.sum(axis=0)
        # Embedding gradients
        demb_flat = dhidden @ W1.T  # (n_batch, d*E)
        demb = demb_flat.reshape(n_batch, d, E)
        dshared_emb = np.zeros_like(shared_emb)
        dpos_emb = np.zeros_like(pos_emb)
        # Accumulate gradients for shared embeddings (scatter-add)
        np.add.at(dshared_emb, X_batch, demb)
        dpos_emb = demb.sum(axis=0)
        # Loss
        loss = -np.log(probs[np.arange(n_batch), y_batch] + 1e-12).mean()
        return loss, [dshared_emb, dpos_emb, dW1, db1, dW2, db2]

    def evaluate(X_eval, y_eval, params):
        logits, _, _ = forward(X_eval, params)
        preds = logits.argmax(axis=1)
        return (preds == y_eval).mean()

    best_tune_acc = -1.0
    best_params = None
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        # Shuffle training data
        order = rng.permutation(len(train_X))
        for s in range(0, len(train_X), BATCH):
            idx = order[s:s + BATCH]
            X_batch, y_batch = train_X[idx], train_y[idx]
            loss, grads = loss_and_grad(X_batch, y_batch, params)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        tune_acc = evaluate(tune_X, tune_y, params)
        if tune_acc > best_tune_acc:
            best_tune_acc = tune_acc
            best_params = [p.copy() for p in params]
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break

    # Retrain on full dataset for best_epoch epochs (deterministic: same seed, same order each epoch)
    params = best_params
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    full_order = rng.permutation(n)  # fixed order for full retraining
    for epoch in range(best_epoch):
        for s in range(0, n, BATCH):
            idx = full_order[s:s + BATCH]
            X_batch, y_batch = X[idx], y[idx]
            loss, grads = loss_and_grad(X_batch, y_batch, params)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights.bin
    # Magic: 0x454D4245 ('EMBE' little-endian)
    # Header: magic, d, E, H, C (5 int32)
    # Then byte_to_index[256] (uint8)
    # Then shared_emb (V*E float32), pos_emb (d*E float32),
    # W1 (d*E*H float32), b1 (H float32), W2 (H*C float32), b2 (C float32)
    shared_emb, pos_emb, W1, b1, W2, b2 = params
    header = struct.pack("<5i", 0x454D4245, d, E, H, C)
    map_bytes = byte_to_index.tobytes()
    body = (shared_emb.astype("<f4").tobytes() +
            pos_emb.astype("<f4").tobytes() +
            W1.astype("<f4").tobytes() +
            b1.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() +
            b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + map_bytes + body)

if __name__ == "__main__":
    main()
```

```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Each input record: 16 bytes. Output: 1 byte class index (0..64). */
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
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x454D4245) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }

    // Expected file size: header(20) + map(256) + floats
    long expected = 20 + 256 +
        (long)C * E * 4 +           // shared_emb
        (long)d * E * 4 +           // pos_emb
        (long)d * E * H * 4 +       // W1
        (long)H * 4 +               // b1
        (long)H * C * 4 +           // W2
        (long)C * 4;                // b2
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    unsigned char *byte_to_index = wb + 20;
    float *shared_emb = (float *)(wb + 20 + 256);
    float *pos_emb = shared_emb + (long)C * E;
    float *W1 = pos_emb + (long)d * E;
    float *b1 = W1 + (long)d * E * H;
    float *W2 = b1 + H;
    float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *flat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Build concatenated embedding: for each position, shared_emb[byte] + pos_emb[pos]
        for (int j = 0; j < d; j++) {
            unsigned char byte = xi[j];
            int idx = byte_to_index[byte];
            if (idx == 255) idx = 0; // fallback, should not happen
            const float *s = shared_emb + (long)idx * E;
            const float *p = pos_emb + (long)j * E;
            float *dst = flat + (long)j * E;
            for (int e = 0; e < E; e++) dst[e] = s[e] + p[e];
        }

        // Hidden layer: ReLU(flat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < d * E; f++) sum += flat[f] * W1[(long)f * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer: hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(flat); free(hidden); free(logits);
    if (x) free(x);
    free(wb);
    return 0;
}
```