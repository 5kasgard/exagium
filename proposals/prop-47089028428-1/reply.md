```hypothesis
We propose a two-hidden-layer MLP with per-position lookup tables (family "label-mlp2"). The first layer uses one-hot embeddings per byte position, followed by two ReLU layers (256 and 128 units). This architecture captures higher-order n-gram interactions while remaining fast at inference (O(d*H1 + H1*H2 + H2*C) ops). With H1=256, H2=128, we expect to exceed the 0.5157 accuracy of Kneser-Ney on dev, or match it at lower CPU cost due to table-based inference. If dev accuracy stays below 0.50, the model lacks capacity/regularization for this task.
```

```python
"""Two-hidden-layer MLP with per-position lookup tables (label-mlp2).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x4D4C5032, d, H1, H2, C; float32 T[d*256*H1], b1[H1], W2[H1*H2], b2[H2], W3[H2*C], b3[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
H1 = 256
H2 = 128

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(X_bytes)
    assert len(y_bytes) == n
    # Convert to numpy arrays
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)

    # Build per-position encodings (one-hot over observed values in full train set)
    enc = []
    for j in range(d):
        vals = np.unique(X[:, j])
        E = np.zeros((256, len(vals)), dtype=np.float32)
        E[vals, np.arange(len(vals))] = 1.0
        enc.append(E)
    k = sum(E.shape[1] for E in enc)

    # Split: last 20% for validation (tuning split)
    split = int(n * 0.8)
    idx = np.arange(n)
    train_idx, val_idx = idx[:split], idx[split:]

    # Build Z matrices (concatenated one-hot)
    def build_Z(indices):
        Z_parts = [enc[j][X[indices, j]] for j in range(d)]
        return np.concatenate(Z_parts, axis=1).astype(np.float32)

    Z_train = build_Z(train_idx)
    y_train = y[train_idx]
    Z_val = build_Z(val_idx)
    y_val = y[val_idx]

    rng = np.random.default_rng(SEED)

    # Initialize weights
    W1 = (rng.uniform(-1, 1, (k, H1)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        # logits: (batch, C), yy: (batch,)
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    def forward(Z):
        a1 = Z @ W1 + b1
        h1 = np.maximum(a1, 0)
        a2 = h1 @ W2 + b2
        h2 = np.maximum(a2, 0)
        logits = h2 @ W3 + b3
        return a1, h1, a2, h2, logits

    def backward(Z, yy, a1, h1, a2, h2, logits):
        g3 = softmax_grad(logits, yy)  # (batch, C)
        grad_W3 = h2.T @ g3 + L2 * W3
        grad_b3 = g3.sum(axis=0)
        g2 = (g3 @ W3.T) * (a2 > 0)
        grad_W2 = h1.T @ g2 + L2 * W2
        grad_b2 = g2.sum(axis=0)
        g1 = (g2 @ W2.T) * (a1 > 0)
        grad_W1 = Z.T @ g1 + L2 * W1
        grad_b1 = g1.sum(axis=0)
        return [grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]

    def evaluate(Z, yy):
        _, _, _, _, logits = forward(Z)
        pred = logits.argmax(axis=1)
        return (pred == yy).mean()

    # Train on 80% with validation
    n_train = Z_train.shape[0]
    best_val_acc = -1.0
    best_epoch = 0
    t = 0
    for epoch in range(1, min(MAX_EPOCHS, math.ceil(SAMPLES / n_train)) + 1):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx_batch = order[s:s + BATCH]
            Z_batch, y_batch = Z_train[idx_batch], y_train[idx_batch]
            a1, h1, a2, h2, logits = forward(Z_batch)
            grads = backward(Z_batch, y_batch, a1, h1, a2, h2, logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        val_acc = evaluate(Z_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            # Save best params
            best_params = [p.copy() for p in params]

    print(f"Best validation accuracy: {best_val_acc:.4f} at epoch {best_epoch}", file=sys.stderr)

    # Retrain on full dataset for best_epoch epochs
    # Reinitialize with same seed
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H1)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    Z_full = build_Z(idx)
    y_full = y
    n_full = n
    for epoch in range(1, best_epoch + 1):
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx_batch = order[s:s + BATCH]
            Z_batch, y_batch = Z_full[idx_batch], y_full[idx_batch]
            a1, h1, a2, h2, logits = forward(Z_batch)
            grads = backward(Z_batch, y_batch, a1, h1, a2, h2, logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Build lookup tables T for first layer: T[j, byte, h1] = E_j[byte] @ W1[offset:offset+dim_j]
    T = np.zeros((d, 256, H1), dtype=np.float32)
    off = 0
    for j, E in enumerate(enc):
        dim = E.shape[1]
        T[j] = E @ W1[off:off + dim]
        off += dim
    T_flat = T.reshape(-1).astype("<f4")  # d*256*H1

    # Pack weights
    magic = 0x4D4C5032  # "MLP2"
    header = struct.pack("<5i", magic, d, H1, H2, C)
    out = header
    out += T_flat.tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-mlp2 inference: ./infer weights.bin in.rec N
 * Input: 16 bytes per record. Output: 1 byte class index.
 * Weights format: magic(0x4D4C5032), d, H1, H2, C (int32),
 *   T[d*256*H1] (float32), b1[H1], W2[H1*H2], b2[H2], W3[H2*C], b3[C]. */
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
    if (nw < 20 || hd[0] != 0x4D4C5032) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (d != 16 || C != 65 || H1 <= 0 || H2 <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 20
        + (size_t)d * 256 * H1 * sizeof(float)
        + (size_t)H1 * sizeof(float)
        + (size_t)H1 * H2 * sizeof(float)
        + (size_t)H2 * sizeof(float)
        + (size_t)H2 * C * sizeof(float)
        + (size_t)C * sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expected %zu\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (size_t)d * 256 * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (size_t)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (size_t)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc1 = malloc(sizeof(float) * H1);
    float *h1 = malloc(sizeof(float) * H1);
    float *acc2 = malloc(sizeof(float) * H2);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // First layer: acc1 = b1 + sum_j T[j, xi[j], :]
        memcpy(acc1, b1, H1 * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *t = T + ((size_t)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) acc1[u] += t[u];
        }
        // ReLU
        for (int u = 0; u < H1; u++) h1[u] = acc1[u] > 0.0f ? acc1[u] : 0.0f;

        // Second layer: acc2 = b2 + h1 @ W2
        memcpy(acc2, b2, H2 * sizeof(float));
        for (int u = 0; u < H1; u++) {
            float hu = h1[u];
            if (hu == 0.0f) continue;
            const float *w = W2 + (size_t)u * H2;
            for (int v = 0; v < H2; v++) acc2[v] += hu * w[v];
        }
        // ReLU
        for (int v = 0; v < H2; v++) h2[v] = acc2[v] > 0.0f ? acc2[v] : 0.0f;

        // Output layer: logits = b3 + h2 @ W3
        memcpy(logits, b3, C * sizeof(float));
        for (int v = 0; v < H2; v++) {
            float hv = h2[v];
            if (hv == 0.0f) continue;
            const float *w = W3 + (size_t)v * C;
            for (int c = 0; c < C; c++) logits[c] += hv * w[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```