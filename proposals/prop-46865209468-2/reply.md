```hypothesis
Propose label-embedding-mlp: learned embeddings for categorical columns + normalized ordinal columns fed to a small ReLU MLP. Embeddings reduce dimensionality vs one-hot, capture interactions, and keep inference fast (lookup + small matmul). Expect >0.855 dev accuracy at <1500 Ir/item. Fails if accuracy ≤0.8524 or cost >2000 Ir/item.
```

```python
"""label-embedding-mlp: embeddings for categorical, normalization for ordinal, one ReLU hidden layer.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Tuning grid (searched on last 20% of train.in)
EMB_DIMS = [4, 8]
HIDDEN_SIZES = [8, 16, 32]
LEARNING_RATES = [1e-3, 3e-3]
L2_VALUES = [1e-4, 1e-5]
SEED = 1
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


def split_train_tune(X, y, tune_frac=0.2):
    n = X.shape[0]
    tune_size = int(n * tune_frac)
    idx = np.arange(n)
    # last 20% in file order
    tune_idx = idx[-tune_size:]
    train_idx = idx[:-tune_size]
    return X[train_idx], y[train_idx], X[tune_idx], y[tune_idx]


def compute_ordinal_stats(X, ordinal_cols):
    means = X[:, ordinal_cols].mean(axis=0).astype(np.float32)
    stds = X[:, ordinal_cols].std(axis=0).astype(np.float32)
    stds[stds == 0] = 1.0
    return means, stds


def forward(X, cat_cols, ord_cols, embeddings, ord_means, ord_stds, W1, b1, W2, b2):
    """X: (batch, d) uint8. Returns logits (batch, C)."""
    batch = X.shape[0]
    parts = []
    for j in range(X.shape[1]):
        if j in cat_cols:
            emb = embeddings[cat_cols.index(j)]  # (256, emb_dim)
            parts.append(emb[X[:, j]])           # (batch, emb_dim)
        else:
            idx = ord_cols.index(j)
            x = X[:, j].astype(np.float32)
            x = (x - ord_means[idx]) / ord_stds[idx]
            parts.append(x[:, None])
    Z = np.concatenate(parts, axis=1).astype(np.float32)  # (batch, input_dim)
    H = np.maximum(Z @ W1 + b1, 0, dtype=np.float32)
    logits = H @ W2 + b2
    return logits


def softmax_cross_entropy_grad(logits, y):
    """Return gradient of loss w.r.t logits, shape (batch, C)."""
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)


def train_config(X_tr, y_tr, X_val, y_val, cat_cols, ord_cols, emb_dim, H, lr, l2, rng):
    n_tr, d = X_tr.shape
    C = 2
    num_cat = len(cat_cols)
    num_ord = len(ord_cols)
    input_dim = num_ord + num_cat * emb_dim

    # Initialize embeddings (256, emb_dim) for each categorical column
    embeddings = [rng.normal(0, 0.01, (256, emb_dim)).astype(np.float32) for _ in range(num_cat)]
    # Ordinal stats computed on training set
    ord_means, ord_stds = compute_ordinal_stats(X_tr, ord_cols)

    # MLP weights
    W1 = rng.normal(0, np.sqrt(2.0 / input_dim), (input_dim, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.normal(0, np.sqrt(2.0 / H), (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = embeddings + [W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    best_val_acc = -1.0
    best_params = None

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
    for epoch in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]

            # Forward
            logits = forward(Xb, cat_cols, ord_cols, embeddings, ord_means, ord_stds, W1, b1, W2, b2)
            g_logits = softmax_cross_entropy_grad(logits, yb)  # (batch, C)

            # Backprop
            # Reconstruct hidden layer
            Z = []
            for j in range(d):
                if j in cat_cols:
                    emb = embeddings[cat_cols.index(j)]
                    Z.append(emb[Xb[:, j]])
                else:
                    oidx = ord_cols.index(j)
                    x = Xb[:, j].astype(np.float32)
                    x = (x - ord_means[oidx]) / ord_stds[oidx]
                    Z.append(x[:, None])
            Z = np.concatenate(Z, axis=1)
            H_pre = Z @ W1 + b1
            H_act = np.maximum(H_pre, 0)

            # Gradients for W2, b2
            g_W2 = H_act.T @ g_logits + l2 * W2
            g_b2 = g_logits.sum(axis=0)

            # Gradient into hidden layer
            g_H = g_logits @ W2.T
            g_H_pre = g_H * (H_pre > 0)

            # Gradients for W1, b1
            g_W1 = Z.T @ g_H_pre + l2 * W1
            g_b1 = g_H_pre.sum(axis=0)

            # Gradients for embeddings
            g_embeddings = []
            for ci, j in enumerate(cat_cols):
                g_emb = np.zeros((256, emb_dim), np.float32)
                np.add.at(g_emb, Xb[:, j], g_H_pre[:, ci*emb_dim:(ci+1)*emb_dim])
                g_emb += l2 * embeddings[ci]
                g_embeddings.append(g_emb)

            # Gradient for ordinal stats? No, they are fixed (precomputed).

            grads = g_embeddings + [g_W1, g_b1, g_W2, g_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation accuracy
        val_logits = forward(X_val, cat_cols, ord_cols, embeddings, ord_means, ord_stds, W1, b1, W2, b2)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    return best_val_acc, best_params, ord_means, ord_stds


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]

    cat_cols = [j for j, t in enumerate(types) if t == "categorical"]
    ord_cols = [j for j, t in enumerate(types) if t == "ordinal"]

    # Split train / tune (last 20%)
    X_tr, y_tr, X_val, y_val = split_train_tune(X, y)

    rng = np.random.default_rng(SEED)
    best_overall_acc = -1.0
    best_config = None
    best_params = None
    best_ord_means = None
    best_ord_stds = None

    # Grid search
    for emb_dim in EMB_DIMS:
        for H in HIDDEN_SIZES:
            for lr in LEARNING_RATES:
                for l2 in L2_VALUES:
                    rng_config = np.random.default_rng(SEED)  # reset for each config
                    val_acc, params, o_means, o_stds = train_config(
                        X_tr, y_tr, X_val, y_val, cat_cols, ord_cols, emb_dim, H, lr, l2, rng_config
                    )
                    if val_acc > best_overall_acc:
                        best_overall_acc = val_acc
                        best_config = (emb_dim, H, lr, l2)
                        best_params = params
                        best_ord_means = o_means
                        best_ord_stds = o_stds

    print(f"Best config: emb_dim={best_config[0]}, H={best_config[1]}, lr={best_config[2]}, l2={best_config[3]}, val_acc={best_overall_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best config
    rng_full = np.random.default_rng(SEED)
    _, final_params, final_ord_means, final_ord_stds = train_config(
        X, y, X[:1], y[:1], cat_cols, ord_cols, *best_config, rng_full
    )  # dummy val set, we only need the final params after full training
    # Actually train_config does early stopping on val; we want to train on full without early stopping.
    # Let's just run a fixed number of epochs on full data.
    # We'll reuse the training loop but without validation.
    n, d = X.shape
    emb_dim, H, lr, l2 = best_config
    num_cat = len(cat_cols)
    num_ord = len(ord_cols)
    input_dim = num_ord + num_cat * emb_dim

    embeddings = final_params[:num_cat]
    W1, b1, W2, b2 = final_params[num_cat:]

    # Adam state
    params = embeddings + [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(epochs):
        order = rng_full.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]

            logits = forward(Xb, cat_cols, ord_cols, embeddings, final_ord_means, final_ord_stds, W1, b1, W2, b2)
            g_logits = softmax_cross_entropy_grad(logits, yb)

            # Backprop (same as before)
            Z = []
            for j in range(d):
                if j in cat_cols:
                    emb = embeddings[cat_cols.index(j)]
                    Z.append(emb[Xb[:, j]])
                else:
                    oidx = ord_cols.index(j)
                    x = Xb[:, j].astype(np.float32)
                    x = (x - final_ord_means[oidx]) / final_ord_stds[oidx]
                    Z.append(x[:, None])
            Z = np.concatenate(Z, axis=1)
            H_pre = Z @ W1 + b1
            H_act = np.maximum(H_pre, 0)

            g_W2 = H_act.T @ g_logits + l2 * W2
            g_b2 = g_logits.sum(axis=0)
            g_H = g_logits @ W2.T
            g_H_pre = g_H * (H_pre > 0)
            g_W1 = Z.T @ g_H_pre + l2 * W1
            g_b1 = g_H_pre.sum(axis=0)

            g_embeddings = []
            for ci, j in enumerate(cat_cols):
                g_emb = np.zeros((256, emb_dim), np.float32)
                np.add.at(g_emb, Xb[:, j], g_H_pre[:, ci*emb_dim:(ci+1)*emb_dim])
                g_emb += l2 * embeddings[ci]
                g_embeddings.append(g_emb)

            grads = g_embeddings + [g_W1, g_b1, g_W2, g_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Final parameters
    embeddings = params[:num_cat]
    W1, b1, W2, b2 = params[num_cat:]

    # Write weights.bin
    # Magic: 0x454D4244 ('EMBD' little-endian as written by struct.pack("<I", 0x454D4244))
    # Format: magic, d, emb_dim, H, C, cat_flags[14] (uint8),
    # then for each cat col (in column order): embedding (256*emb_dim float32)
    # then for each ord col (in column order): mean, std (float32 each)
    # then W1 (input_dim*H), b1 (H), W2 (H*C), b2 (C) all float32
    cat_flags = bytearray(1 if j in cat_cols else 0 for j in range(d))
    input_dim = num_ord + num_cat * emb_dim

    out = bytearray()
    out += struct.pack("<I", 0x454D4244)
    out += struct.pack("<iiiii", d, emb_dim, H, C, num_cat)  # num_cat for convenience
    out += cat_flags
    for emb in embeddings:
        out += emb.astype("<f4").tobytes()
    for m, s in zip(final_ord_means, final_ord_stds):
        out += struct.pack("<ff", m, s)
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embedding-mlp infer.c
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (d=14). Output: 1 byte class index. */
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
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Parse header
    if (nw < 4 + 5*4 + 14) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | (uint32_t)wb[3]<<24;
    if (magic != 0x454D4244) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t *hd = (int32_t*)(wb + 4);
    int d = hd[0];
    int emb_dim = hd[1];
    int H = hd[2];
    int C = hd[3];
    int num_cat = hd[4];
    unsigned char *cat_flags = wb + 4 + 5*4;
    if (d != 14 || C != 2 || num_cat < 0 || num_cat > d) { fprintf(stderr, "bad header values\n"); return 3; }

    // Pointers into weight data
    const float *p = (const float*)(cat_flags + d);
    // Embeddings for each categorical column (in column order)
    const float *embeddings[14] = {0};
    int cat_count = 0;
    for (int j = 0; j < d; j++) {
        if (cat_flags[j]) {
            embeddings[j] = p;
            p += 256 * emb_dim;
            cat_count++;
        }
    }
    if (cat_count != num_cat) { fprintf(stderr, "cat count mismatch\n"); return 3; }

    // Ordinal means and stds
    const float *ord_means = p;
    int num_ord = d - num_cat;
    p += num_ord;
    const float *ord_stds = p;
    p += num_ord;

    int input_dim = num_ord + num_cat * emb_dim;
    const float *W1 = p; p += (long)input_dim * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p; p += C;

    // Validate total size
    long expected = (char*)p - (char*)wb;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    // Allocate buffers
    float *hidden = (float*)malloc(sizeof(float) * H);
    float *logits = (float*)malloc(sizeof(float) * C);
    float *input_vec = (float*)malloc(sizeof(float) * input_dim);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Build input vector
        int idx = 0;
        for (int j = 0; j < d; j++) {
            if (cat_flags[j]) {
                const float *emb = embeddings[j];
                const float *row = emb + xi[j] * emb_dim;
                memcpy(input_vec + idx, row, emb_dim * sizeof(float));
                idx += emb_dim;
            } else {
                // ordinal: need to know which ordinal index this is
                // We can precompute mapping but here we just count ordinals seen so far.
                // Since we iterate in column order, we can keep a running ordinal index.
                // But we need the mean/std for this specific ordinal column.
                // We'll compute ordinal index by counting previous ordinal columns.
                int ord_idx = 0;
                for (int jj = 0; jj < j; jj++) if (!cat_flags[jj]) ord_idx++;
                float val = xi[j];
                input_vec[idx] = (val - ord_means[ord_idx]) / ord_stds[ord_idx];
                idx++;
            }
        }
        if (idx != input_dim) { fprintf(stderr, "input dim mismatch\n"); return 3; }

        // Hidden layer: ReLU(input_vec @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int k = 0; k < input_dim; k++) sum += input_vec[k] * W1[(long)k * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer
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

    free(hidden); free(logits); free(input_vec);
    free(wb); if (x) free(x);
    return 0;
}
```