```hypothesis
Family: label-emb-mlp (embedding MLP). Replaces one-hot encoding with learned dense embeddings for categorical features, drastically reducing input dimension (from thousands to ~77) while preserving representational power. A single ReLU layer then captures feature interactions more efficiently than label-linear. Tuned on the last 20% of train.in for embedding size (4–16), hidden units (16–32), and learning rate. Failure: dev accuracy ≤ 0.8524 or inference cost ≥ label-linear.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR_GRID = [1e-3, 3e-3]
EMB_DIM_GRID = [4, 8, 16]
HIDDEN_GRID = [16, 32]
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


def softmax_grad(logits, y):
    """Return gradient of cross-entropy w.r.t logits."""
    m = logits.max(axis=1, keepdims=True)
    e = np.exp(logits - m)
    p = e / e.sum(axis=1, keepdims=True)
    p[np.arange(len(y)), y] -= 1.0
    return p / len(y)


def train_eval(X_tr, y_tr, X_val, y_val, types, emb_dim, H, lr, epochs, rng):
    d = X_tr.shape[1]
    C = 2
    cat_cols = [j for j, t in enumerate(types) if t == "categorical"]
    ord_cols = [j for j, t in enumerate(types) if t == "ordinal"]
    emb_dims = []
    for j in range(d):
        if j in cat_cols:
            emb_dims.append(emb_dim)
        else:
            emb_dims.append(1)
    K = sum(emb_dims)
    W = H if H else C

    # Ordinal normalization (on training split)
    ord_mean = {}
    ord_std = {}
    for j in ord_cols:
        v = X_tr[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        ord_mean[j] = mu
        ord_std[j] = sd

    # Initialize embeddings for categorical features
    E = []
    for j in range(d):
        if j in cat_cols:
            e = rng.uniform(-1, 1, (256, emb_dim)).astype(np.float32) * math.sqrt(6.0 / emb_dim)
            E.append(e)
        else:
            # fixed ordinal embedding: normalized value for each byte
            vals = (np.arange(256) - ord_mean[j]) / ord_std[j]
            E.append(vals[:, None].astype(np.float32))

    # Initialize weights
    W1 = rng.uniform(-1, 1, (K, W)).astype(np.float32) * math.sqrt(6.0 / K)
    b1 = np.zeros(W, np.float32)
    if H:
        W2 = rng.uniform(-1, 1, (H, C)).astype(np.float32) * math.sqrt(6.0 / H)
        b2 = np.zeros(C, np.float32)
    else:
        W2 = b2 = None

    # Adam state
    params = [W1, b1]
    if H:
        params += [W2, b2]
    for j in cat_cols:
        params.append(E[j])
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Offsets for W1 slices
    offsets = [0]
    for ed in emb_dims:
        offsets.append(offsets[-1] + ed)

    t = 0
    n = X_tr.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            bs = len(yb)

            # Forward: build concatenated embeddings
            emb_list = [E[j][xb[:, j]] for j in range(d)]
            X_emb = np.concatenate(emb_list, axis=1)  # (bs, K)
            Z = X_emb @ W1 + b1
            if H:
                A = np.maximum(Z, 0)
                S = A @ W2 + b2
            else:
                S = Z

            # Loss gradient
            g = softmax_grad(S, yb)

            # Backward
            grads = []
            if H:
                dA = g @ W2.T
                dZ = dA * (Z > 0)
                grads.append(W2)
                grads.append(b2)
                W2_grad = A.T @ g + L2 * W2
                b2_grad = g.sum(0)
            else:
                dZ = g

            W1_grad = X_emb.T @ dZ + L2 * W1
            b1_grad = dZ.sum(0)

            # Gradient for embeddings (only categorical)
            dX_emb = dZ @ W1.T  # (bs, K)
            E_grads = []
            for j in range(d):
                if j in cat_cols:
                    sl = slice(offsets[j], offsets[j+1])
                    gj = dX_emb[:, sl]
                    grad = np.zeros_like(E[j])
                    np.add.at(grad, xb[:, j], gj)
                    grad += L2 * E[j]
                    E_grads.append(grad)
                else:
                    E_grads.append(None)

            # Collect all gradients in same order as params
            all_grads = [W1_grad, b1_grad]
            if H:
                all_grads += [W2_grad, b2_grad]
            for j in cat_cols:
                all_grads.append(E_grads[j])

            # Adam update
            t += 1
            for p, gr, (m, v) in zip(params, all_grads, state):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Evaluate on validation set
    n_val = X_val.shape[0]
    correct = 0
    for s in range(0, n_val, BATCH):
        xb = X_val[s:s+BATCH]
        yb = y_val[s:s+BATCH]
        emb_list = [E[j][xb[:, j]] for j in range(d)]
        X_emb = np.concatenate(emb_list, axis=1)
        Z = X_emb @ W1 + b1
        if H:
            A = np.maximum(Z, 0)
            S = A @ W2 + b2
        else:
            S = Z
        pred = S.argmax(axis=1)
        correct += (pred == yb).sum()
    acc = correct / n_val
    return acc, (E, W1, b1, W2, b2, ord_mean, ord_std, emb_dims)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    types = card["input"]["types"]
    C = card["classes"]
    d = X.shape[1]

    # Split: last 20% for tuning (file order)
    n = X.shape[0]
    tune_size = n // 5
    train_size = n - tune_size
    X_tr, X_val = X[:train_size], X[train_size:]
    y_tr, y_val = y[:train_size], y[train_size:]

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_cfg = None
    best_model = None

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / train_size))

    for emb_dim in EMB_DIM_GRID:
        for H in HIDDEN_GRID:
            for lr in LR_GRID:
                # Use a derived seed for each config to keep deterministic
                cfg_seed = SEED + hash((emb_dim, H, lr)) % (2**32)
                cfg_rng = np.random.default_rng(cfg_seed)
                acc, model = train_eval(X_tr, y_tr, X_val, y_val, types, emb_dim, H, lr, epochs, cfg_rng)
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = (emb_dim, H, lr)
                    best_model = model

    # Retrain on full dataset with best config
    emb_dim, H, lr = best_cfg
    final_rng = np.random.default_rng(SEED)
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    # We don't need validation accuracy now, just the model
    # Reuse train_eval but with full data and a dummy validation set (we'll ignore its accuracy)
    _, final_model = train_eval(X, y, X[:1], y[:1], types, emb_dim, H, lr, epochs_full, final_rng)
    E, W1, b1, W2, b2, ord_mean, ord_std, emb_dims = final_model

    # Build T tables for export: T[j] = E[j] @ W1_j  (256 x W)
    W = H if H else C
    offsets = [0]
    for ed in emb_dims:
        offsets.append(offsets[-1] + ed)
    T_list = []
    for j in range(d):
        sl = slice(offsets[j], offsets[j+1])
        W1_j = W1[sl, :]
        T_j = E[j] @ W1_j  # (256, W)
        T_list.append(T_j.astype(np.float32))
    T_stack = np.stack(T_list)  # (d, 256, W)

    # Write weights.bin
    magic = 0x54424C31
    out = struct.pack("<4i", magic, d, H, C)
    out += T_stack.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    if H:
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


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