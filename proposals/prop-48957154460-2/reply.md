```hypothesis
We propose a "label-embedding" family: each of the 14 byte features gets a learned 256×E embedding table; the 14 embeddings are summed and fed to a linear 2-class classifier. This captures feature similarities and low-order interactions while keeping inference at O(d·E) per item. On Adult, ordinal and categorical columns are already quantized to 256 values, so embeddings can replace one-hot + z-score. We expect it to exceed label-linear (0.8524) dev accuracy with comparable or lower CPU cost. If dev accuracy ≤ 0.8524 or instructions/item ≥ label-linear, the hypothesis fails.
```

```python
"""label-embedding: train.py
Embedding sum + linear classifier for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
EMBED_SIZES = [8, 16, 32]
LEARNING_RATES = [0.01, 0.03]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(scores, y):
    """scores (B, C), y (B,) -> dScores (B, C)"""
    B = scores.shape[0]
    max_s = scores.max(axis=1, keepdims=True)
    exp_s = np.exp(scores - max_s)
    probs = exp_s / exp_s.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B

def train_epoch(X, y, emb_tables, W_out, b_out, lr, l2, batch_size, rng, adam_state):
    """One epoch, returns updated parameters and adam_state."""
    n = X.shape[0]
    order = rng.permutation(n)
    params = emb_tables + [W_out, b_out]
    for s in range(0, n, batch_size):
        idx = order[s:s + batch_size]
        xb = X[idx]
        yb = y[idx]
        B = xb.shape[0]

        # Forward: sum embeddings
        h = np.zeros((B, W_out.shape[0]), dtype=np.float32)
        for j, table in enumerate(emb_tables):
            h += table[xb[:, j]]

        scores = h @ W_out + b_out
        dscores = softmax_cross_entropy_grad(scores, yb)

        # Gradients
        dW_out = h.T @ dscores + l2 * W_out
        db_out = dscores.sum(axis=0) + l2 * b_out
        dh = dscores @ W_out.T

        demb_tables = []
        for j, table in enumerate(emb_tables):
            demb = np.zeros_like(table)
            np.add.at(demb, xb[:, j], dh)
            demb += l2 * table
            demb_tables.append(demb)

        grads = demb_tables + [dW_out, db_out]

        # Adam update
        t = adam_state['t'] + 1
        for i, (p, g) in enumerate(zip(params, grads)):
            m, v = adam_state['m'][i], adam_state['v'][i]
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        adam_state['t'] = t
    return emb_tables, W_out, b_out, adam_state

def evaluate(X, y, emb_tables, W_out, b_out):
    h = np.zeros((X.shape[0], W_out.shape[0]), dtype=np.float32)
    for j, table in enumerate(emb_tables):
        h += table[X[:, j]]
    scores = h @ W_out + b_out
    preds = scores.argmax(axis=1)
    return (preds == y).mean()

def train_model(X, y, E, lr, epochs, batch_size, seed, l2):
    """Train on (X,y) from scratch, return emb_tables, W_out, b_out."""
    d = X.shape[1]
    C = 2
    rng = np.random.default_rng(seed)
    # Initialize embeddings: small random
    emb_tables = [rng.uniform(-0.01, 0.01, (256, E)).astype(np.float32) for _ in range(d)]
    W_out = rng.uniform(-0.01, 0.01, (E, C)).astype(np.float32)
    b_out = np.zeros(C, dtype=np.float32)
    params = emb_tables + [W_out, b_out]
    adam_state = {
        't': 0,
        'm': [np.zeros_like(p) for p in params],
        'v': [np.zeros_like(p) for p in params]
    }
    for _ in range(epochs):
        emb_tables, W_out, b_out, adam_state = train_epoch(
            X, y, emb_tables, W_out, b_out, lr, l2, batch_size, rng, adam_state
        )
    return emb_tables, W_out, b_out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    C = card["classes"]

    # Split: last 20% for tuning
    n_val = int(0.2 * n)
    X_train, X_val = X[:-n_val], X[-n_val:]
    y_train, y_val = y[:-n_val], y[-n_val:]

    # Epoch budget
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_train)))

    best_acc = -1.0
    best_E = EMBED_SIZES[0]
    best_lr = LEARNING_RATES[0]

    # Hyperparameter search on validation set
    for E in EMBED_SIZES:
        for lr in LEARNING_RATES:
            emb_tables, W_out, b_out = train_model(
                X_train, y_train, E, lr, epochs, BATCH, SEED, L2
            )
            acc = evaluate(X_val, y_val, emb_tables, W_out, b_out)
            if acc > best_acc:
                best_acc = acc
                best_E = E
                best_lr = lr

    # Retrain on full data with best config
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    emb_tables, W_out, b_out = train_model(
        X, y, best_E, best_lr, epochs_full, BATCH, SEED, L2
    )

    # Pack weights: magic, d, E, C; then embeddings (d*256*E), W_out (E*C), b_out (C)
    magic = 0x454D4244  # "EMBD"
    header = struct.pack("<4i", magic, d, best_E, C)
    # Embeddings: for each feature, 256 x E floats
    emb_bytes = b"".join(table.astype("<f4").tobytes() for table in emb_tables)
    out_bytes = W_out.astype("<f4").tobytes() + b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + emb_bytes + out_bytes)

if __name__ == "__main__":
    main()
```

```c
/* label-embedding: infer.c
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (d=14). Output: 1 byte class index. */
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
    if (nw < 16 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (C != 2 || d != 14 || E <= 0 || E > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * E + (long)E * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 4);                 // d * 256 * E
    const float *W_out = emb + (long)d * 256 * E;               // E * C
    const float *b_out = W_out + (long)E * C;                   // C

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(E, sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // zero h
        for (int e = 0; e < E; e++) h[e] = 0.0f;

        // sum embeddings
        for (int j = 0; j < d; j++) {
            const float *eptr = emb + ((long)j * 256 + xi[j]) * E;
            for (int e = 0; e < E; e++) h[e] += eptr[e];
        }

        // linear layer
        for (int c = 0; c < C; c++) scores[c] = b_out[c];
        for (int e = 0; e < E; e++) {
            float he = h[e];
            for (int c = 0; c < C; c++) scores[c] += he * W_out[(long)e * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```