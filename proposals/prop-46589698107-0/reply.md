```hypothesis
Propose "label-embmlp": an MLP with learned embeddings for categorical features and normalized scalars for ordinal features. This captures nonlinear interactions and reduces dimensionality vs. one-hot, aiming to beat label-linear (0.8524) while keeping inference fast via per-byte lookup tables. Failure: dev accuracy ≤ label-linear or inference cost significantly higher.
```

```python
"""label-embmlp: MLP with embeddings for categorical, normalized scalars for ordinal.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports per-byte lookup tables (same layout as label-linear but different magic)."""
import json, math, struct, sys
import numpy as np

# Fixed seed for final training
SEED = 1
# Hyperparameter grid for tuning (last 20% of train.in)
GRID = [
    {"E": 4, "H": 16, "lr": 3e-3},
    {"E": 4, "H": 16, "lr": 1e-2},
    {"E": 4, "H": 32, "lr": 3e-3},
    {"E": 4, "H": 32, "lr": 1e-2},
    {"E": 8, "H": 16, "lr": 3e-3},
    {"E": 8, "H": 16, "lr": 1e-2},
    {"E": 8, "H": 32, "lr": 3e-3},
    {"E": 8, "H": 32, "lr": 1e-2},
]
BATCH = 64
L2 = 1e-4
TUNE_EPOCHS = 30
FINAL_EPOCHS = 100
SAMPLES_PER_EPOCH = 600000  # for epoch count ceiling

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    # logits: (batch, C), y: (batch,)
    batch = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(batch), y] -= 1.0
    return probs / batch

def evaluate(logits, y):
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_model(X, y, types, config, seed, epochs, verbose=False):
    """Train on given data, return parameters and best validation accuracy if validation set provided."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    C = 2
    E = config["E"]
    H = config["H"]
    lr = config["lr"]

    # Identify ordinal/categorical indices
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    n_ord = len(ord_idx)
    n_cat = len(cat_idx)
    D = n_ord + n_cat * E

    # Normalization stats for ordinal features (compute on given X)
    ord_mean = np.zeros(n_ord, np.float32)
    ord_std = np.ones(n_ord, np.float32)
    for i, j in enumerate(ord_idx):
        v = X[:, j].astype(np.float64)
        ord_mean[i] = v.mean()
        ord_std[i] = v.std() or 1.0

    # Initialize embeddings for categorical features (256 x E each)
    embeddings = []
    for _ in range(n_cat):
        emb = rng.uniform(-1, 1, (256, E)).astype(np.float32) * math.sqrt(6.0 / (256 + E))
        embeddings.append(emb)

    # Initialize MLP weights
    W1 = rng.uniform(-1, 1, (D, H)).astype(np.float32) * math.sqrt(6.0 / D)
    b1 = np.zeros(H, np.float32)
    W2 = rng.uniform(-1, 1, (H, C)).astype(np.float32) * math.sqrt(6.0 / H)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    embeddings_arr = embeddings  # list of arrays
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    emb_state = [(np.zeros_like(e), np.zeros_like(e)) for e in embeddings_arr]

    t = 0
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            batch_size = len(idx)

            # Build input batch Z (batch_size, D)
            Z = np.empty((batch_size, D), np.float32)
            col = 0
            # Ordinal features
            for i, j in enumerate(ord_idx):
                vals = xb[:, j].astype(np.float32)
                Z[:, col] = (vals - ord_mean[i]) / ord_std[i]
                col += 1
            # Categorical features
            for i, j in enumerate(cat_idx):
                Z[:, col:col+E] = embeddings_arr[i][xb[:, j]]
                col += E

            # Forward
            a = Z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2

            # Loss gradient
            g = softmax_cross_entropy_grad(logits, yb)  # (batch, C)

            # Backprop
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[a <= 0] = 0.0  # ReLU gradient
            grad_W1 = Z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)

            # Gradient for embeddings
            grad_embeddings = [np.zeros_like(e) for e in embeddings_arr]
            col = n_ord
            for i, j in enumerate(cat_idx):
                # gh shape (batch, H), embedding lookup gradient: for each sample, add gh[sample] to embedding[xb[sample, j]]
                # We can accumulate via np.add.at
                np.add.at(grad_embeddings[i], xb[:, j], gh)
                grad_embeddings[i] += L2 * embeddings_arr[i]

            # Adam update
            t += 1
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            for p, gr, (m, v) in zip(params, grads, state):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            for e, gr, (m, v) in zip(embeddings_arr, grad_embeddings, emb_state):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                e -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        if verbose:
            # Quick training accuracy
            Z_full = np.empty((n, D), np.float32)
            col = 0
            for i, j in enumerate(ord_idx):
                Z_full[:, col] = (X[:, j].astype(np.float32) - ord_mean[i]) / ord_std[i]
                col += 1
            for i, j in enumerate(cat_idx):
                Z_full[:, col:col+E] = embeddings_arr[i][X[:, j]]
                col += E
            a_full = Z_full @ W1 + b1
            h_full = np.maximum(a_full, 0)
            logits_full = h_full @ W2 + b2
            acc = evaluate(logits_full, y)
            print(f"  epoch {epoch+1}: train acc {acc:.4f}")

    return {
        "ord_idx": ord_idx, "cat_idx": cat_idx,
        "ord_mean": ord_mean, "ord_std": ord_std,
        "embeddings": embeddings_arr,
        "W1": W1, "b1": b1, "W2": W2, "b2": b2,
        "E": E, "H": H, "D": D
    }

def compute_tables(model, d, types):
    """Compute per-byte lookup tables T[j][v] of size H."""
    ord_idx = model["ord_idx"]
    cat_idx = model["cat_idx"]
    ord_mean = model["ord_mean"]
    ord_std = model["ord_std"]
    embeddings = model["embeddings"]
    W1 = model["W1"]
    H = model["H"]
    E = model["E"]
    n_ord = len(ord_idx)
    n_cat = len(cat_idx)

    T = np.zeros((d, 256, H), np.float32)
    # Ordinal features
    for i, j in enumerate(ord_idx):
        w_row = W1[i]  # (H,)
        for v in range(256):
            norm = (v - ord_mean[i]) / ord_std[i]
            T[j, v] = norm * w_row
    # Categorical features
    for i, j in enumerate(cat_idx):
        w_block = W1[n_ord + i*E : n_ord + (i+1)*E]  # (E, H)
        emb = embeddings[i]  # (256, E)
        T[j] = emb @ w_block  # (256, H)
    return T

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)

    # Split for tuning: last 20%
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)

    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    print(f"Total {n} samples, train {len(X_train)}, tune {len(X_tune)}", file=sys.stderr)

    best_acc = -1.0
    best_config = None
    best_model = None

    for config in GRID:
        print(f"Trying config: {config}", file=sys.stderr)
        model = train_model(X_train, y_train, types, config, seed=SEED, epochs=TUNE_EPOCHS)
        # Evaluate on tune
        D = model["D"]
        E = model["E"]
        H = model["H"]
        n_tune = len(X_tune)
        Z_tune = np.empty((n_tune, D), np.float32)
        col = 0
        for i, j in enumerate(model["ord_idx"]):
            Z_tune[:, col] = (X_tune[:, j].astype(np.float32) - model["ord_mean"][i]) / model["ord_std"][i]
            col += 1
        for i, j in enumerate(model["cat_idx"]):
            Z_tune[:, col:col+E] = model["embeddings"][i][X_tune[:, j]]
            col += E
        a_tune = Z_tune @ model["W1"] + model["b1"]
        h_tune = np.maximum(a_tune, 0)
        logits_tune = h_tune @ model["W2"] + model["b2"]
        acc = evaluate(logits_tune, y_tune)
        print(f"  tune acc: {acc:.4f}", file=sys.stderr)
        if acc > best_acc:
            best_acc = acc
            best_config = config
            best_model = model

    print(f"Best config: {best_config} with acc {best_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best config
    print("Retraining on full data...", file=sys.stderr)
    final_model = train_model(X, y, types, best_config, seed=SEED, epochs=FINAL_EPOCHS, verbose=True)

    # Compute lookup tables
    T = compute_tables(final_model, d, types)
    H = final_model["H"]
    W = H  # since H>0

    # Pack weights.bin
    # Magic: 0x454D424D ("EMBM" little-endian)
    magic = 0x454D424D
    out = struct.pack("<4i", magic, d, H, C)
    # T: d * 256 * W floats
    out += T.astype("<f4").tobytes()
    # b1: W floats
    out += final_model["b1"].astype("<f4").tobytes()
    # W2: H * C floats
    out += final_model["W2"].astype("<f4").tobytes()
    # b2: C floats
    out += final_model["b2"].astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)
    print(f"Written weights.bin ({len(out)} bytes)", file=sys.stderr)

if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class index.
 * Weights format: magic 0x454D424D, d, H, C; float32 T[d][256][W], b1[W], W2[H][C], b2[C] (W=H). */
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
    if (nw < 16 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights\n"); return 3; }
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