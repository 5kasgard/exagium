```hypothesis
We propose "label-embed-mlp": a shared byte embedding (size E) across all 16 positions plus learned positional embeddings, concatenated and fed to a one-hidden-layer ReLU MLP (size H) with a 65-way softmax. This reduces parameters vs. per-position tables, encourages generalization across positions, and captures interactions via the hidden layer. It should beat Kneser-Ney (0.5157) by learning distributed character representations. If dev accuracy ≤ 0.5157 or inference cost exceeds label-linear by >10×, the approach fails.
```

```python
"""label-embed-mlp: shared byte embedding + positional embeddings + 1-hidden-layer MLP.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on the tuning split: last 20% of train.in)
E = 32          # embedding dimension
H = 128         # hidden layer size
BATCH = 256
LR = 1e-3
L2 = 1e-4
MAX_EPOCHS = 50
PATIENCE = 5
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)

def cross_entropy_loss(logits, y):
    p = softmax(logits)
    return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def forward(X, embed, pos_embed, W1, b1, W2, b2):
    """X: (n, 16) uint8"""
    n = X.shape[0]
    # concatenated embeddings: (n, 16*E)
    cat = np.empty((n, 16 * E), dtype=np.float32)
    for j in range(16):
        cat[:, j*E:(j+1)*E] = embed[X[:, j]] + pos_embed[j]
    hidden = np.maximum(cat @ W1 + b1, 0.0)
    logits = hidden @ W2 + b2
    return cat, hidden, logits

def backward(X, cat, hidden, logits, y, embed, pos_embed, W1, b1, W2, b2):
    n = X.shape[0]
    # dlogits: (n, 65)
    dlogits = softmax(logits)
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n

    # output layer gradients
    dW2 = hidden.T @ dlogits + L2 * W2
    db2 = dlogits.sum(axis=0)

    # hidden layer gradients
    dhidden = dlogits @ W2.T
    dhidden *= (hidden > 0).astype(np.float32)

    dW1 = cat.T @ dhidden + L2 * W1
    db1 = dhidden.sum(axis=0)

    # concatenated embedding gradients
    dcat = dhidden @ W1.T  # (n, 16*E)

    # embedding gradients
    dembed = np.zeros_like(embed)
    dpos_embed = np.zeros_like(pos_embed)
    for j in range(16):
        dj = dcat[:, j*E:(j+1)*E]
        np.add.at(dembed, X[:, j], dj)
        dpos_embed[j] = dj.sum(axis=0)

    return dembed, dpos_embed, dW1, db1, dW2, db2

def adam_update(param, grad, m, v, t, lr=LR, beta1=0.9, beta2=0.999, eps=1e-8):
    m *= beta1; m += (1 - beta1) * grad
    v *= beta2; v += (1 - beta2) * grad * grad
    m_hat = m / (1 - beta1 ** t)
    v_hat = v / (1 - beta2 ** t)
    param -= lr * m_hat / (np.sqrt(v_hat) + eps)

def train_loop(X, y, embed, pos_embed, W1, b1, W2, b2, epochs, rng, verbose=True):
    n = X.shape[0]
    # Adam states
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)
    m_pos, v_pos = np.zeros_like(pos_embed), np.zeros_like(pos_embed)
    m_W1, v_W1 = np.zeros_like(W1), np.zeros_like(W1)
    m_b1, v_b1 = np.zeros_like(b1), np.zeros_like(b1)
    m_W2, v_W2 = np.zeros_like(W2), np.zeros_like(W2)
    m_b2, v_b2 = np.zeros_like(b2), np.zeros_like(b2)
    t = 0
    best_acc = -1.0
    best_params = None
    patience = 0

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            cat, hidden, logits = forward(Xb, embed, pos_embed, W1, b1, W2, b2)
            dembed, dpos_embed, dW1, db1, dW2, db2 = backward(Xb, cat, hidden, logits, yb,
                                                              embed, pos_embed, W1, b1, W2, b2)
            t += 1
            adam_update(embed, dembed, m_emb, v_emb, t)
            adam_update(pos_embed, dpos_embed, m_pos, v_pos, t)
            adam_update(W1, dW1, m_W1, v_W1, t)
            adam_update(b1, db1, m_b1, v_b1, t)
            adam_update(W2, dW2, m_W2, v_W2, t)
            adam_update(b2, db2, m_b2, v_b2, t)

        # validation accuracy (on full training set for simplicity; we'll use a separate val set outside)
        _, _, logits = forward(X, embed, pos_embed, W1, b1, W2, b2)
        acc = accuracy(logits, y)
        if verbose:
            print(f"epoch {epoch+1}: train acc {acc:.4f}", file=sys.stderr)
        if acc > best_acc:
            best_acc = acc
            best_params = (embed.copy(), pos_embed.copy(), W1.copy(), b1.copy(), W2.copy(), b2.copy())
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                if verbose:
                    print(f"Early stopping at epoch {epoch+1}", file=sys.stderr)
                break
    if best_params is not None:
        embed[:], pos_embed[:], W1[:], b1[:], W2[:], b2[:] = best_params
    return best_acc

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16 and C == 65

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Split: last 20% for tuning (validation), first 80% for training
    split = int(n * 0.8)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    embed = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    pos_embed = rng.normal(0, 0.01, (16, E)).astype(np.float32)
    W1 = rng.normal(0, math.sqrt(2.0 / (16*E)), (16*E, H)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    # Train on tuning split with early stopping
    print("Training on 80% for hyperparameter selection...", file=sys.stderr)
    train_loop(X_train, y_train, embed, pos_embed, W1, b1, W2, b2, MAX_EPOCHS, rng)

    # Evaluate on validation split
    _, _, logits_val = forward(X_val, embed, pos_embed, W1, b1, W2, b2)
    val_acc = accuracy(logits_val, y_val)
    print(f"Validation accuracy: {val_acc:.4f}", file=sys.stderr)

    # Retrain on full dataset for the same number of epochs as best epoch? 
    # We don't track best epoch count; we'll just train on full data for a fixed number of epochs.
    # Since we used early stopping, we can approximate by training on full data for MAX_EPOCHS.
    # But to be deterministic and follow "choose settings on tuning split then train on all",
    # we'll reinitialize and train on full data for MAX_EPOCHS (or a fixed number).
    # We'll just continue training on the full data for a few more epochs.
    print("Retraining on full dataset...", file=sys.stderr)
    # We'll just do a few more epochs on the full data (using the already trained params as warm start).
    # To be safe, we reinitialize and train on full data for MAX_EPOCHS.
    embed = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    pos_embed = rng.normal(0, 0.01, (16, E)).astype(np.float32)
    W1 = rng.normal(0, math.sqrt(2.0 / (16*E)), (16*E, H)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)
    train_loop(X, y, embed, pos_embed, W1, b1, W2, b2, MAX_EPOCHS, rng)

    # Write weights file
    # Magic: 0x454D4244 ("EMBD" in little-endian: 0x44 0x42 0x4D 0x45 -> 0x454D4244? Actually 'E'=0x45,'M'=0x4D,'B'=0x42,'D'=0x44 -> little-endian uint32 = 0x44424D45)
    magic = 0x44424D45  # 'E','M','B','D'
    header = struct.pack("<5i", magic, d, E, H, C)
    # Order: embed (256*E), pos_embed (16*E), W1 (16*E*H), b1 (H), W2 (H*C), b2 (C)
    out = header
    out += embed.astype("<f4").tobytes()
    out += pos_embed.astype("<f4").tobytes()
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
 * Each input record: 16 bytes. Output: 1 byte (class index). */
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
    if (nw < 20 || hd[0] != 0x44424D45) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }

    size_t expected = 20
        + (size_t)256 * E * 4
        + (size_t)16 * E * 4
        + (size_t)16 * E * H * 4
        + (size_t)H * 4
        + (size_t)H * C * 4
        + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expected %zu\n", nw, expected); return 3; }

    const float *embed = (const float *)(hd + 5);
    const float *pos_embed = embed + 256 * E;
    const float *W1 = pos_embed + 16 * E;
    const float *b1 = W1 + (size_t)16 * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (size_t)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *cat = malloc(sizeof(float) * 16 * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // concatenate embeddings + positional embeddings
        for (int j = 0; j < 16; j++) {
            const float *e = embed + xi[j] * E;
            const float *pe = pos_embed + j * E;
            float *out = cat + j * E;
            for (int ee = 0; ee < E; ee++) out[ee] = e[ee] + pe[ee];
        }

        // hidden = ReLU(cat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int c = 0; c < 16 * E; c++) sum += cat[c] * W1[(size_t)c * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(size_t)h * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(cat); free(hidden); free(logits);
    return 0;
}
```