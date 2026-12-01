```hypothesis
Family: label-mlp8 – a one-hidden-layer MLP with 8 ReLU units, using per-byte lookup tables for the first layer (same format as label-linear). The 8x8 optdigits pixels have non-linear interactions (e.g., loops, crossings) that a linear model misses; a tiny hidden layer captures these with only ~600 multiply-adds per item (vs 640 for linear). If dev accuracy ≤ 0.962 or instructions/item > 6000, the model does not improve cost-effectively over label-linear.
```

```python
"""Table family with one ReLU hidden layer (H=8) for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports per-byte lookup tables: magic 0x54424C31, d, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

# Fixed architecture
H = 8
# Hyperparameter grid for tuning split search
LR_GRID = [1e-3, 3e-3, 1e-2]
L2_GRID = [1e-4, 1e-5]
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def encode_features(X, means, stds):
    """X: (n, d) uint8 -> Z: (n, d) float32 (ordinal z-scored)"""
    n, d = X.shape
    Z = np.empty((n, d), dtype=np.float32)
    for j in range(d):
        Z[:, j] = (X[:, j].astype(np.float32) - means[j]) / stds[j]
    return Z

def make_encoding_matrices(means, stds):
    """Return list of (256,1) float32 matrices for each feature."""
    enc = []
    for j in range(len(means)):
        v = np.arange(256, dtype=np.float32)
        E = ((v - means[j]) / stds[j])[:, None]   # (256,1)
        enc.append(E.astype(np.float32))
    return enc

def init_params(k, H, C, rng):
    # Xavier uniform for ReLU (factor sqrt(6/k) for W1, sqrt(6/H) for W2)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return W1, b1, W2, b2

def softmax_grad(logits, y):
    """logits: (n, C), y: (n,) -> gradient (n, C) float32"""
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return (probs / len(y)).astype(np.float32)

def train_epoch(Z, y, W1, b1, W2, b2, lr, l2, batch, rng, state, t):
    n = Z.shape[0]
    order = rng.permutation(n)
    for s in range(0, n, batch):
        idx = order[s:s + batch]
        z, yy = Z[idx], y[idx]
        # forward
        a = z @ W1 + b1
        h = np.maximum(a, 0, dtype=np.float32)
        logits = h @ W2 + b2
        g = softmax_grad(logits, yy)                 # (batch, C)
        # backward
        gh = (g @ W2.T) * (a > 0)                    # (batch, H)
        dW1 = z.T @ gh + l2 * W1
        db1 = gh.sum(axis=0)
        dW2 = h.T @ g + l2 * W2
        db2 = g.sum(axis=0)
        grads = [dW1, db1, dW2, db2]
        params = [W1, b1, W2, b2]
        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m, v = state[i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return t

def evaluate(Z, y, W1, b1, W2, b2):
    a = Z @ W1 + b1
    h = np.maximum(a, 0)
    logits = h @ W2 + b2
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_model(Z_train, y_train, Z_val, y_val, H, C, lr, l2, seed):
    k = Z_train.shape[1]
    rng = np.random.default_rng(seed)
    W1, b1, W2, b2 = init_params(k, H, C, rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in [W1, b1, W2, b2]]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(Z_train)))
    for _ in range(max_epochs):
        t = train_epoch(Z_train, y_train, W1, b1, W2, b2, lr, l2, BATCH, rng, state, t)
    val_acc = evaluate(Z_val, y_val, W1, b1, W2, b2)
    return val_acc, (W1, b1, W2, b2)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    n = len(X)
    val_size = n // 5
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    # Compute normalization on training split
    means = X[train_idx].mean(axis=0).astype(np.float32)
    stds = X[train_idx].std(axis=0).astype(np.float32)
    stds[stds == 0] = 1.0

    Z_train = encode_features(X[train_idx], means, stds)
    Z_val = encode_features(X[val_idx], means, stds)
    y_train, y_val = y[train_idx], y[val_idx]

    # Hyperparameter search on validation split
    best_acc = -1.0
    best_lr, best_l2 = LR_GRID[0], L2_GRID[0]
    search_seed = SEED
    for lr in LR_GRID:
        for l2 in L2_GRID:
            acc, _ = train_model(Z_train, y_train, Z_val, y_val, H, C, lr, l2, search_seed)
            search_seed += 1
            if acc > best_acc:
                best_acc, best_lr, best_l2 = acc, lr, l2

    # Retrain on full dataset with best hyperparameters
    means_full = X.mean(axis=0).astype(np.float32)
    stds_full = X.std(axis=0).astype(np.float32)
    stds_full[stds_full == 0] = 1.0
    Z_full = encode_features(X, means_full, stds_full)
    _, (W1, b1, W2, b2) = train_model(Z_full, y, Z_full, y, H, C, best_lr, best_l2, SEED)

    # Build per-byte lookup tables
    enc = make_encoding_matrices(means_full, stds_full)
    T = []
    for j in range(d):
        T.append((enc[j] @ W1[j:j+1, :]).astype(np.float32))  # (256, H)
    T_stacked = np.stack(T)  # (d, 256, H)

    # Write weights.bin
    magic = 0x54424C31
    header = struct.pack("<4i", magic, d, H, C)
    body = T_stacked.astype("<f4").tobytes()
    body += b1.astype("<f4").tobytes()
    body += W2.astype("<f4").tobytes()
    body += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). Format: see train.py. */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```