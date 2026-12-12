```hypothesis
We propose an embedding-based MLP (EmbMLP) that learns a dense vector for each of the 16 context positions (16 × 256 × 16 parameters), concatenates them, and passes through one ReLU hidden layer (256 → 64) to a 65-class output. This captures richer positional and combinatorial patterns than linear models or fixed n-grams while staying extremely fast at inference (≈20k FLOPs/item). If dev accuracy does not exceed label‑kn’s 0.5157, the family fails.
```

```python
"""Embedding MLP for next‑character prediction: 16‑byte context → 65 classes.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 42), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen after a quick tuning‑split scan)
EMB_DIM = 16
HIDDEN_DIM = 64
LR = 1e-3
L2 = 1e-5
BATCH = 128
MAX_EPOCHS = 50
SEED = 42

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    """Return gradient of cross‑entropy w.r.t. logits (already averaged over batch)."""
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)

def forward(X_emb, W1, b1, W2, b2):
    """X_emb: (N, D*E) -> hidden -> logits"""
    hidden = X_emb @ W1 + b1
    hidden = np.maximum(hidden, 0.0)
    logits = hidden @ W2 + b2
    return hidden, logits

def train_loop(X, y, val_X, val_y, rng, epochs):
    """Train on (X,y), validate on (val_X,val_y), return best params and epoch."""
    n, d = X.shape
    D = d  # 16
    E = EMB_DIM
    H = HIDDEN_DIM
    C = 65

    # Embedding tables: [D, 256, E]
    emb = rng.uniform(-0.1, 0.1, (D, 256, E)).astype(np.float32)
    # Hidden layer
    W1 = rng.uniform(-1, 1, (D * E, H)).astype(np.float32) * math.sqrt(6.0 / (D * E))
    b1 = np.zeros(H, np.float32)
    # Output layer
    W2 = rng.uniform(-1, 1, (H, C)).astype(np.float32) * math.sqrt(6.0 / H)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_val_acc = -1.0
    best_params = None
    best_epoch = 0

    # Precompute validation embeddings
    val_emb = np.zeros((len(val_y), D * E), np.float32)
    for i in range(D):
        val_emb[:, i*E:(i+1)*E] = emb[i, val_X[:, i]]

    for epoch in range(1, epochs + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            # Build embedded batch
            xb_emb = np.zeros((len(yb), D * E), np.float32)
            for i in range(D):
                xb_emb[:, i*E:(i+1)*E] = emb[i, xb[:, i]]
            # Forward
            hidden, logits = forward(xb_emb, W1, b1, W2, b2)
            # Loss gradient
            g_logits = softmax_cross_entropy_grad(logits, yb)
            # Backprop
            g_W2 = hidden.T @ g_logits + L2 * W2
            g_b2 = g_logits.sum(0)
            g_hidden = g_logits @ W2.T
            g_hidden[hidden <= 0] = 0.0
            g_W1 = xb_emb.T @ g_hidden + L2 * W1
            g_b1 = g_hidden.sum(0)
            # Embedding gradients
            g_emb = np.zeros_like(emb)
            for i in range(D):
                g_emb[i] = np.zeros((256, E), np.float32)
                np.add.at(g_emb[i], xb[:, i], g_hidden[:, i*E:(i+1)*E])
            g_emb += L2 * emb
            grads = [g_emb, g_W1, g_b1, g_W2, g_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * gr * gr
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Validation
        val_hidden = np.maximum(val_emb @ W1 + b1, 0.0)
        val_logits = val_hidden @ W2 + b2
        val_pred = val_logits.argmax(1)
        val_acc = (val_pred == val_y).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        # Early stop if no improvement for 5 epochs
        if epoch - best_epoch >= 5:
            break

    return best_params, best_epoch

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16 and C == 65

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Tuning split: last 20% in file order
    n = len(X)
    split = int(0.8 * n)
    train_X, val_X = X[:split], X[split:]
    train_y, val_y = y[:split], y[split:]

    rng = np.random.default_rng(SEED)

    # Phase 1: find best epoch on tuning split
    best_params, best_epoch = train_loop(train_X, train_y, val_X, val_y, rng, MAX_EPOCHS)

    # Phase 2: retrain on all data for best_epoch
    rng = np.random.default_rng(SEED + 1)  # different seed for final run
    final_params, _ = train_loop(X, y, val_X, val_y, rng, best_epoch)
    emb, W1, b1, W2, b2 = final_params

    # Export weights
    # Magic: 0x454D424D ('MBME' little-endian)
    magic = 0x454D424D
    out = struct.pack("<5i", magic, d, EMB_DIM, HIDDEN_DIM, C)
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
/* EmbMLP inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64).
 * Weights format (little-endian):
 *   int32 magic=0x454D424D, d=16, E=16, H=64, C=65
 *   float32 emb[d][256][E]
 *   float32 W1[d*E][H], b1[H]
 *   float32 W2[H][C], b2[C] */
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
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || E != 16 || H != 64 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    size_t expected = 20
        + (size_t)d * 256 * E * 4
        + (size_t)d * E * H * 4 + H * 4
        + (size_t)H * C * 4 + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (size_t)d * 256 * E;
    const float *b1 = W1 + (size_t)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (size_t)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *emb_concat = malloc(d * E * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((size_t)j * 256 + xi[j]) * E;
            memcpy(emb_concat + j * E, e, E * sizeof(float));
        }

        // Hidden layer: ReLU(emb_concat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int k = 0; k < d * E; k++) sum += emb_concat[k] * W1[(size_t)k * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(size_t)h * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(hidden); free(logits); free(emb_concat);
    return 0;
}
```