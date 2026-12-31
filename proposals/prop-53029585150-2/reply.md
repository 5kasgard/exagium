```hypothesis
Propose a two-hidden-layer MLP family "label-mlp2" with 64 and 32 ReLU units. The first layer uses per-feature lookup tables (like label-linear) for fast inference on the 64 ordinal pixel-count features. A deeper network should capture feature interactions better than the single-layer label-mlp16 (0.9770) or label-gbdt (0.9791), while staying compact. Hyperparameters (learning rate, epochs) are chosen on the last 20% of train.in, then the model is retrained on all data. Failure: dev accuracy ≤ 0.980 or instructions/item > 50k.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed architecture
H1 = 64
H2 = 32
SEED = 12345
LR_GRID = [1e-3, 3e-3]
EPOCHS_GRID = [50, 100]
L2 = 1e-4
BATCH = 64
MAX_EPOCHS_FINAL = 100  # upper bound, actual from grid

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_encodings(X, card):
    """Return list of encoding matrices E_j (256 x k_j) for each feature."""
    d = card["input"]["bytes"]
    E_list = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu = v.mean()
            sd = v.std() or 1.0
            E = ((np.arange(256, dtype=np.float64) - mu) / sd).reshape(-1, 1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float64)
            E[vals, np.arange(len(vals))] = 1.0
        E_list.append(E.astype(np.float32))
    return E_list

def encode_batch(X, E_list):
    """X: (n, d) uint8 -> (n, total_k) float32"""
    return np.concatenate([E_list[j][X[:, j]] for j in range(len(E_list))], axis=1)

def compute_lookup_tables(E_list, W1):
    """E_list: list of (256, k_j), W1: (total_k, H1) -> T: (d, 256, H1)"""
    d = len(E_list)
    H1 = W1.shape[1]
    T = np.zeros((d, 256, H1), dtype=np.float32)
    offset = 0
    for j, E in enumerate(E_list):
        k = E.shape[1]
        T[j] = E @ W1[offset:offset + k]
        offset += k
    return T

def forward(Z, params, relu=True):
    """Z: (n, total_k) -> logits (n, C)"""
    W1, b1, W2, b2, W3, b3 = params
    h1 = Z @ W1 + b1
    a1 = np.maximum(h1, 0) if relu else h1
    h2 = a1 @ W2 + b2
    a2 = np.maximum(h2, 0) if relu else h2
    logits = a2 @ W3 + b3
    return logits, (h1, a1, h2, a2)

def loss_and_grad(Z, y, params, L2):
    n = Z.shape[0]
    logits, (h1, a1, h2, a2) = forward(Z, params)
    # softmax cross-entropy
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    dlogits = probs / n  # (n, C)

    W1, b1, W2, b2, W3, b3 = params
    dW3 = a2.T @ dlogits + L2 * W3
    db3 = dlogits.sum(axis=0)
    da2 = dlogits @ W3.T
    da2 *= (h2 > 0)
    dW2 = a1.T @ da2 + L2 * W2
    db2 = da2.sum(axis=0)
    da1 = da2 @ W2.T
    da1 *= (h1 > 0)
    dW1 = Z.T @ da1 + L2 * W1
    db1 = da1.sum(axis=0)
    return (dW1, db1, dW2, db2, dW3, db3)

def accuracy(Z, y, params):
    logits = forward(Z, params)[0]
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_model(X, y, lr, epochs, rng, card, X_val=None, y_val=None):
    """Train on (X,y), optionally evaluate on (X_val,y_val). Return params and val_acc (or None)."""
    E_list = build_encodings(X, card)
    Z = encode_batch(X, E_list)
    n, total_k = Z.shape
    C = card["classes"]

    # Initialize parameters
    W1 = (rng.uniform(-1, 1, (total_k, H1)) * math.sqrt(6.0 / total_k)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2, W3, b3]

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Validation encoding
    Z_val = None
    if X_val is not None:
        Z_val = encode_batch(X_val, E_list)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Z_batch = Z[idx]
            y_batch = y[idx]
            grads = loss_and_grad(Z_batch, y_batch, params, L2)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    val_acc = None
    if Z_val is not None:
        val_acc = accuracy(Z_val, y_val, params)
    return params, E_list, val_acc

def save_weights(params, E_list, card, out_path):
    W1, b1, W2, b2, W3, b3 = params
    d = card["input"]["bytes"]
    C = card["classes"]
    # Compute lookup tables for inference
    T = compute_lookup_tables(E_list, W1)  # (d, 256, H1)
    # Pack: magic, d, H1, H2, C
    magic = 0x4D4C5032  # "MLP2" little-endian
    header = struct.pack("<5i", magic, d, H1, H2, C)
    # All arrays as little-endian float32
    body = (T.astype("<f4").tobytes() +
            b1.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() +
            b2.astype("<f4").tobytes() +
            W3.astype("<f4").tobytes() +
            b3.astype("<f4").tobytes())
    with open(out_path, "wb") as f:
        f.write(header + body)

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_all = X_all.shape[0]
    n_val = int(0.2 * n_all)
    n_train = n_all - n_val
    X_train, y_train = X_all[:n_train], y_all[:n_train]
    X_val, y_val = X_all[n_train:], y_all[n_train:]

    rng = np.random.default_rng(SEED)

    # Grid search on validation split
    best_val = -1.0
    best_lr = LR_GRID[0]
    best_epochs = EPOCHS_GRID[0]
    for lr in LR_GRID:
        for epochs in EPOCHS_GRID:
            params, E_list, val_acc = train_model(X_train, y_train, lr, epochs, rng, card, X_val, y_val)
            print(f"lr={lr}, epochs={epochs}, val_acc={val_acc:.4f}", file=sys.stderr)
            if val_acc > best_val:
                best_val = val_acc
                best_lr = lr
                best_epochs = epochs

    print(f"Best: lr={best_lr}, epochs={best_epochs}, val_acc={best_val:.4f}", file=sys.stderr)

    # Final training on all data
    rng_final = np.random.default_rng(SEED)  # fresh RNG for reproducibility
    params, E_list, _ = train_model(X_all, y_all, best_lr, best_epochs, rng_final, card)
    save_weights(params, E_list, card, sys.argv[4])

if __name__ == "__main__":
    main()
```

```c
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
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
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
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)d * 256 * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *acc1 = malloc(sizeof(float) * H1);
    float *acc2 = malloc(sizeof(float) * H2);
    float *acc3 = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(acc1, b1, H1 * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H1;
            for (int w = 0; w < H1; w++) acc1[w] += t[w];
        }
        for (int w = 0; w < H1; w++) if (acc1[w] < 0.0f) acc1[w] = 0.0f;

        memcpy(acc2, b2, H2 * sizeof(float));
        for (int u = 0; u < H1; u++) {
            float h = acc1[u];
            if (h <= 0.0f) continue;
            const float *w2 = W2 + (long)u * H2;
            for (int v = 0; v < H2; v++) acc2[v] += h * w2[v];
        }
        for (int v = 0; v < H2; v++) if (acc2[v] < 0.0f) acc2[v] = 0.0f;

        memcpy(acc3, b3, C * sizeof(float));
        for (int v = 0; v < H2; v++) {
            float h = acc2[v];
            if (h <= 0.0f) continue;
            const float *w3 = W3 + (long)v * C;
            for (int c = 0; c < C; c++) acc3[c] += h * w3[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc3[c] > acc3[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(acc1); free(acc2); free(acc3);
    return 0;
}
```