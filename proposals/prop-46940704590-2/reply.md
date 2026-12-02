```hypothesis
Family: label-embmlp (embedding + one-hidden-layer MLP). Categorical features get learned embeddings (dim 8), ordinal features are z-scored; concatenated into a 70-dim vector, passed through a 32-unit ReLU layer, then 2-class output. Trained with Adam (lr=3e-3, L2=1e-4) on the tuning split (last 20% of train) to pick hyperparameters, then on all data. Expected to beat label-linear (0.8524) by capturing categorical interactions; if dev accuracy ≤0.8524 the hypothesis fails.
```

```python
"""label-embmlp: embedding MLP for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid searched on the tuning split (last 20% of train.in)
GRID = {
    "E_dim": [8, 16],
    "H": [16, 32],
    "lr": [1e-3, 3e-3],
    "L2": [1e-4, 1e-5],
}
SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
TUNE_EPOCHS = 30  # fewer epochs for grid search


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def split_train_tune(X, y, tune_frac=0.2):
    n = X.shape[0]
    tune_n = int(n * tune_frac)
    return X[:-tune_n], y[:-tune_n], X[-tune_n:], y[-tune_n:]


def accuracy(y_true, y_pred):
    return (y_true == y_pred).mean()


def build_encodings(X, types, E_dim, rng, cat_indices, ord_indices, ord_stats=None):
    """Return list of encoding matrices E_j (256 x dim_j) and total_dim.
    For ordinal: fixed z-score encoding (1 dim). For categorical: learned embeddings (E_dim dims)."""
    enc = []
    total_dim = 0
    for j, t in enumerate(types):
        if t == "ordinal":
            if ord_stats is None:
                v = X[:, j].astype(np.float64)
                mu, sd = v.mean(), v.std() or 1.0
                ord_stats = (mu, sd)
            else:
                mu, sd = ord_stats
            E = ((np.arange(256) - mu) / sd).astype(np.float32)[:, None]  # (256,1)
            enc.append(E)
            total_dim += 1
        else:
            # learned embedding, initialized with Xavier
            E = (rng.uniform(-1, 1, (256, E_dim)) * math.sqrt(6.0 / E_dim)).astype(np.float32)
            enc.append(E)
            total_dim += E_dim
    return enc, total_dim, ord_stats


def forward(X, enc, W1, b1, W2, b2, H):
    """Compute logits for batch X (n x d). Returns (logits, hidden_pre, hidden_post)."""
    n, d = X.shape
    # Build concatenated embeddings
    Z_parts = [enc[j][X[:, j]] for j in range(d)]  # each (n, dim_j)
    Z = np.concatenate(Z_parts, axis=1).astype(np.float32)  # (n, total_dim)
    a = Z @ W1 + b1  # (n, H)
    h = np.maximum(a, 0)
    logits = h @ W2 + b2  # (n, C)
    return logits, a, h


def predict(X, enc, W1, b1, W2, b2, H):
    logits, _, _ = forward(X, enc, W1, b1, W2, b2, H)
    return logits.argmax(axis=1).astype(np.int64)


def train_model(X, y, types, H, E_dim, lr, L2, epochs, rng, ord_stats=None):
    """Train on given data, return (enc, W1, b1, W2, b2, ord_stats)."""
    n, d = X.shape
    cat_indices = [j for j, t in enumerate(types) if t == "categorical"]
    ord_indices = [j for j, t in enumerate(types) if t == "ordinal"]

    enc, total_dim, ord_stats = build_encodings(X, types, E_dim, rng, cat_indices, ord_indices, ord_stats)

    # Initialize weights
    W1 = (rng.uniform(-1, 1, (total_dim, H)) * math.sqrt(6.0 / total_dim)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, 2)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(2, np.float32)

    # Adam state for all parameters: [W1, b1, W2, b2] + embeddings for categorical features
    params = [W1, b1, W2, b2]
    param_names = ["W1", "b1", "W2", "b2"]
    # embeddings are stored in enc for categorical features; we'll keep references
    embed_params = [enc[j] for j in cat_indices]
    params.extend(embed_params)
    param_names.extend([f"emb_{j}" for j in cat_indices])

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # Forward
            logits, a, h = forward(xb, enc, W1, b1, W2, b2, H)
            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            g = (probs / len(yb)).astype(np.float32)  # (batch, C)

            # Backprop
            # Output layer
            dW2 = h.T @ g + L2 * W2
            db2 = g.sum(axis=0)
            dh = g @ W2.T  # (batch, H)
            # ReLU
            dh[a <= 0] = 0.0
            # Hidden layer
            # Need Z for this batch
            Z_parts = [enc[j][xb[:, j]] for j in range(d)]
            Z = np.concatenate(Z_parts, axis=1).astype(np.float32)
            dW1 = Z.T @ dh + L2 * W1
            db1 = dh.sum(axis=0)
            dZ = dh @ W1.T  # (batch, total_dim)

            # Gradient for embeddings (categorical features)
            off = 0
            grads = [dW1, db1, dW2, db2]
            for j in range(d):
                dim_j = enc[j].shape[1]
                if j in cat_indices:
                    # dZ slice for this feature
                    g_emb = dZ[:, off:off + dim_j]  # (batch, E_dim)
                    # Accumulate gradients per embedding index
                    idx_j = xb[:, j]
                    # Use np.add.at for unsorted indices
                    grad_emb = np.zeros_like(enc[j])
                    np.add.at(grad_emb, idx_j, g_emb)
                    grads.append(grad_emb)
                off += dim_j

            t += 1
            # Adam update
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    return enc, W1, b1, W2, b2, ord_stats


def compute_T(enc, W1, types, d):
    """Compute per-feature lookup tables T[j] (256 x W) for inference."""
    W = W1.shape[1]
    T = np.zeros((d, 256, W), dtype=np.float32)
    off = 0
    for j in range(d):
        dim_j = enc[j].shape[1]
        T[j] = enc[j] @ W1[off:off + dim_j]
        off += dim_j
    return T


def save_weights(path, d, H, C, T, b1, W2, b2):
    W = H if H else C
    magic = 0x54424C31
    out = struct.pack("<4i", magic, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    if H:
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
    open(path, "wb").write(out)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    types = card["input"]["types"]
    d = card["input"]["bytes"]
    C = card["classes"]

    rng = np.random.default_rng(SEED)

    # Split train/tune
    X_train, y_train, X_tune, y_tune = split_train_tune(X, y)

    best_acc = -1
    best_cfg = None
    best_model = None

    # Grid search
    for E_dim in GRID["E_dim"]:
        for H in GRID["H"]:
            for lr in GRID["lr"]:
                for L2 in GRID["L2"]:
                    cfg = (E_dim, H, lr, L2)
                    # Train on train split
                    enc, W1, b1, W2, b2, ord_stats = train_model(
                        X_train, y_train, types, H, E_dim, lr, L2, TUNE_EPOCHS, rng
                    )
                    # Evaluate on tune split
                    y_pred = predict(X_tune, enc, W1, b1, W2, b2, H)
                    acc = accuracy(y_tune, y_pred)
                    if acc > best_acc:
                        best_acc = acc
                        best_cfg = cfg
                        best_model = (enc, W1, b1, W2, b2, ord_stats)
                    print(f"  cfg {cfg}: tune acc={acc:.4f}")

    print(f"Best cfg: {best_cfg} with acc={best_acc:.4f}")

    # Retrain on full data with best config
    E_dim, H, lr, L2 = best_cfg
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / X.shape[0]))
    enc, W1, b1, W2, b2, ord_stats = train_model(
        X, y, types, H, E_dim, lr, L2, epochs, rng
    )

    # Compute T tables and save
    T = compute_T(enc, W1, types, d)
    save_weights(sys.argv[4], d, H, C, T, b1, W2, b2)


if __name__ == "__main__":
    main()
```

```c
/* Table family (embedding MLP) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weight format identical to label-linear: magic, d, H, C; T[d][256][W], b1[W]; if H: W2[H][C], b2[C]. */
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