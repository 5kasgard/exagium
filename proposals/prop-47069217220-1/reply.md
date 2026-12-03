```hypothesis
Family: label-mlp2 (two-hidden-layer MLP with shared byte/position embeddings and precomputed first-layer table).
Why: Kneser-Ney (0.5157) captures local n-gram statistics well but cannot model longer-range interactions across the 16-byte context. A two-layer MLP with shared embeddings learns distributed representations of characters and positions, then combines them nonlinearly, allowing it to capture patterns beyond fixed n-grams. The table trick (precomputing position×byte contributions to the first hidden layer) keeps inference fast (only two dense matrix-vector multiplies after the table lookup). If dev accuracy is below 0.50, the model lacks capacity or overfits; if it exceeds 0.52, it beats Kneser-Ney.
```

```python
"""label-mlp2: two-hidden-layer MLP with shared embeddings and precomputed first-layer table.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Architecture hyperparameters (chosen on tuning split, then trained on all train)
E = 32          # embedding size
H1 = 128        # first hidden layer size
H2 = 128        # second hidden layer size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    """Return gradient of cross-entropy w.r.t. logits: (softmax - one_hot) / batch."""
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def train_epoch(X, y, T1, b1, W2, b2, W3, b3, state, t):
    """One epoch of Adam on shuffled minibatches. Returns updated params, state, t."""
    n = X.shape[0]
    order = rng.permutation(n)
    for s in range(0, n, BATCH):
        idx = order[s:s + BATCH]
        xb, yb = X[idx], y[idx]
        # Forward
        h1_pre = np.zeros((len(yb), H1), dtype=np.float32)
        for j in range(16):
            h1_pre += T1[j, xb[:, j]]
        h1_pre += b1
        h1 = np.maximum(h1_pre, 0)
        h2_pre = h1 @ W2 + b2
        h2 = np.maximum(h2_pre, 0)
        logits = h2 @ W3 + b3
        # Backward
        dlogits = softmax_cross_entropy_grad(logits, yb).astype(np.float32)
        # Output layer
        dW3 = (h2.T @ dlogits).astype(np.float32) + L2 * W3
        db3 = dlogits.sum(axis=0).astype(np.float32) + L2 * b3
        # Second hidden layer
        dh2 = (dlogits @ W3.T).astype(np.float32)
        dh2_pre = dh2 * (h2_pre > 0)
        dW2 = (h1.T @ dh2_pre).astype(np.float32) + L2 * W2
        db2 = dh2_pre.sum(axis=0).astype(np.float32) + L2 * b2
        # First hidden layer
        dh1 = (dh2_pre @ W2.T).astype(np.float32)
        dh1_pre = dh1 * (h1_pre > 0)
        db1 = dh1_pre.sum(axis=0).astype(np.float32) + L2 * b1
        dT1 = np.zeros_like(T1)
        for j in range(16):
            np.add.at(dT1[j], xb[:, j], dh1_pre)
        dT1 += L2 * T1
        # Adam updates
        t += 1
        params = [T1, b1, W2, b2, W3, b3]
        grads = [dT1, db1, dW2, db2, dW3, db3]
        for i, (p, g) in enumerate(zip(params, grads)):
            m, v = state[i]
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return t

def evaluate(X, y, T1, b1, W2, b2, W3, b3):
    h1_pre = np.zeros((X.shape[0], H1), dtype=np.float32)
    for j in range(16):
        h1_pre += T1[j, X[:, j]]
    h1_pre += b1
    h1 = np.maximum(h1_pre, 0)
    h2_pre = h1 @ W2 + b2
    h2 = np.maximum(h2_pre, 0)
    logits = h2 @ W3 + b3
    return accuracy(logits, y)

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 16 and C == 65

    global rng
    rng = np.random.default_rng(SEED)

    # Split: last 20% for tuning (file order)
    n = len(X_all)
    split = int(0.8 * n)
    X_train, y_train = X_all[:split], y_all[:split]
    X_tune, y_tune = X_all[split:], y_all[split:]

    # Initialize parameters
    T1 = (rng.uniform(-1, 1, (16, 256, H1)) * math.sqrt(6.0 / (E * 2))).astype(np.float32)
    b1 = np.zeros(H1, dtype=np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, dtype=np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, dtype=np.float32)

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in [T1, b1, W2, b2, W3, b3]]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_train)))
    best_acc, best_epoch = -1, 0
    best_params = None

    for epoch in range(1, max_epochs + 1):
        t = train_epoch(X_train, y_train, T1, b1, W2, b2, W3, b3, state, t)
        acc = evaluate(X_tune, y_tune, T1, b1, W2, b2, W3, b3)
        if acc > best_acc:
            best_acc, best_epoch = acc, epoch
            best_params = [p.copy() for p in [T1, b1, W2, b2, W3, b3]]

    # Retrain on full data for best_epoch epochs
    T1, b1, W2, b2, W3, b3 = [p.copy() for p in best_params]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in [T1, b1, W2, b2, W3, b3]]
    t = 0
    for epoch in range(best_epoch):
        t = train_epoch(X_all, y_all, T1, b1, W2, b2, W3, b3, state, t)

    # Write weights.bin
    # Header: magic, d, H1, H2, C (all int32)
    magic = 0x4D4C5032  # 'MLP2' in little-endian
    header = struct.pack("<5i", magic, d, H1, H2, C)
    # Data: T1 (16*256*H1), b1 (H1), W2 (H1*H2), b2 (H2), W3 (H2*C), b3 (C)  all float32 little-endian
    data = (
        T1.astype("<f4").tobytes() +
        b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes() +
        W3.astype("<f4").tobytes() +
        b3.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + data)

if __name__ == "__main__":
    main()
```

```c
/* label-mlp2 inference: ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte (class index 0..64). */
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
    if (nw < 20 || hd[0] != 0x4D4C5032) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (d != 16 || C != 65 || H1 <= 0 || H2 <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected_floats = (long)d * 256 * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C;
    if (nw != 20 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *T1 = p; p += (long)d * 256 * H1;
    const float *b1 = p; p += H1;
    const float *W2 = p; p += (long)H1 * H2;
    const float *b2 = p; p += H2;
    const float *W3 = p; p += (long)H2 * C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1_pre = malloc(sizeof(float) * H1);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2_pre = malloc(sizeof(float) * H2);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // First layer: sum T1[j][xi[j]]
        memset(h1_pre, 0, sizeof(float) * H1);
        for (int j = 0; j < d; j++) {
            const float *row = T1 + ((long)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) h1_pre[u] += row[u];
        }
        for (int u = 0; u < H1; u++) {
            float v = h1_pre[u] + b1[u];
            h1[u] = v > 0.0f ? v : 0.0f;
        }
        // Second layer
        for (int v = 0; v < H2; v++) {
            float sum = b2[v];
            for (int u = 0; u < H1; u++) sum += h1[u] * W2[(long)u * H2 + v];
            h2_pre[v] = sum;
            h2[v] = sum > 0.0f ? sum : 0.0f;
        }
        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int v = 0; v < H2; v++) sum += h2[v] * W3[(long)v * C + c];
            logits[c] = sum;
        }
        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```