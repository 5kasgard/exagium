```hypothesis
Family: label-emb (embedding + shallow MLP). Categorical features get learned 8-d embeddings; ordinal features are z-scored. A single ReLU layer (H=16) then 2-class output. Precomputes per-byte contribution tables (like label-linear) for fast inference. Expects to match label-mlp16 accuracy (~0.859) with lower latency by avoiding one-hot blowup. Failure sign: dev accuracy ≤ 0.852 (no better than label-linear).
```
```python
"""label-emb: embedding + 1-hidden-layer MLP for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Uses last 20% of train.in for LR tuning.
Exports per-byte lookup tables: magic 0x454D424C, d, H, C; float32 T[d][256][W], b1[W];
if H: float32 W2[H][C], b2[C] (W = H, or C for linear)."""
import json, math, struct, sys

import numpy as np

E = 8          # embedding size for categorical features
H = 16         # hidden size (0 = linear)
SEED = 1
LR_CANDIDATES = [0.03, 0.01, 0.003]
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 50


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def forward(X, ordinal_idx, cat_idx, ord_mean, ord_std, emb, W1, b1, W2, b2, H, C):
    n = X.shape[0]
    # ordinal
    if len(ordinal_idx):
        z_ord = (X[:, ordinal_idx].astype(np.float32) - ord_mean) / ord_std
    else:
        z_ord = np.zeros((n, 0), dtype=np.float32)
    # categorical embeddings
    z_cat = np.concatenate([emb[k][X[:, cat_idx[k]]] for k in range(len(cat_idx))], axis=1) if cat_idx else np.zeros((n, 0), dtype=np.float32)
    x = np.concatenate([z_ord, z_cat], axis=1)
    a = x @ W1 + b1
    if H:
        h = np.maximum(a, 0)
        logits = h @ W2 + b2
    else:
        logits = a
    return logits, (x, a) if H else (x,)


def backward(logits, y, cache, W1, W2, H, C, L2):
    n = logits.shape[0]
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    probs /= n
    if H:
        x, a = cache
        h = np.maximum(a, 0)
        dW2 = h.T @ probs + L2 * W2
        db2 = probs.sum(0)
        dh = probs @ W2.T
        da = dh * (a > 0)
    else:
        x, = cache
        da = probs
    dW1 = x.T @ da + L2 * W1
    db1 = da.sum(0)
    dx = da @ W1.T
    # split dx
    n_ord = x.shape[1] - (W2.shape[0] if H else 0)  # not used directly
    return dW1, db1, (dW2, db2) if H else None, dx


def train_epoch(X, y, ordinal_idx, cat_idx, ord_mean, ord_std, emb, W1, b1, W2, b2, H, C, rng, state, t, lr, L2, batch):
    n = X.shape[0]
    order = rng.permutation(n)
    for s in range(0, n, batch):
        idx = order[s:s + batch]
        xb, yb = X[idx], y[idx]
        logits, cache = forward(xb, ordinal_idx, cat_idx, ord_mean, ord_std, emb, W1, b1, W2, b2, H, C)
        dW1, db1, dW2_db2, dx = backward(logits, yb, cache, W1, W2, H, C, L2)
        # Adam updates
        t += 1
        for i, (p, g) in enumerate(zip([W1, b1], [dW1, db1])):
            m, v = state[i]
            m *= 0.9; m += 0.1 * g; v *= 0.999; v += 0.001 * g * g
            p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        if H:
            dW2, db2 = dW2_db2
            for i, (p, g) in enumerate(zip([W2, b2], [dW2, db2])):
                m, v = state[i + 2]
                m *= 0.9; m += 0.1 * g; v *= 0.999; v += 0.001 * g * g
                p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        # embedding gradients
        if cat_idx:
            dx_cat = dx[:, len(ordinal_idx):]
            off = 0
            for k, cidx in enumerate(cat_idx):
                indices = xb[:, cidx]
                g = dx_cat[:, off:off + E]
                np.add.at(emb[k], indices, g)
                off += E
    return t


def accuracy(X, y, ordinal_idx, cat_idx, ord_mean, ord_std, emb, W1, b1, W2, b2, H, C):
    logits, _ = forward(X, ordinal_idx, cat_idx, ord_mean, ord_std, emb, W1, b1, W2, b2, H, C)
    pred = logits.argmax(1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_all = X_all.shape[0]
    split = int(n_all * 0.8)
    X_train, X_val = X_all[:split], X_all[split:]
    y_train, y_val = y_all[:split], y_all[split:]

    types = card["input"]["types"]
    d = card["input"]["bytes"]
    C = card["classes"]
    ordinal_idx = [i for i, t in enumerate(types) if t == "ordinal"]
    cat_idx = [i for i, t in enumerate(types) if t == "categorical"]

    best_lr = LR_CANDIDATES[0]
    best_acc = -1.0
    best_params = None

    for lr in LR_CANDIDATES:
        # stats on train split
        ord_mean = X_train[:, ordinal_idx].mean(axis=0).astype(np.float32) if ordinal_idx else np.zeros(0, np.float32)
        ord_std = X_train[:, ordinal_idx].std(axis=0).astype(np.float32) if ordinal_idx else np.zeros(0, np.float32)
        ord_std[ord_std == 0] = 1.0

        rng = np.random.default_rng(SEED)
        emb = [rng.normal(0, 0.01, (256, E)).astype(np.float32) for _ in cat_idx]
        input_dim = len(ordinal_idx) + len(cat_idx) * E
        W = H if H else C
        W1 = (rng.uniform(-1, 1, (input_dim, W)) * math.sqrt(6.0 / input_dim)).astype(np.float32)
        b1 = np.zeros(W, np.float32)
        if H:
            W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
            b2 = np.zeros(C, np.float32)
            params = [W1, b1, W2, b2]
        else:
            W2 = b2 = None
            params = [W1, b1]
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

        t = 0
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_train)))
        for _ in range(epochs):
            t = train_epoch(X_train, y_train, ordinal_idx, cat_idx, ord_mean, ord_std,
                            emb, W1, b1, W2, b2, H, C, rng, state, t, lr, L2, BATCH)

        acc = accuracy(X_val, y_val, ordinal_idx, cat_idx, ord_mean, ord_std, emb, W1, b1, W2, b2, H, C)
        if acc > best_acc:
            best_acc = acc
            best_lr = lr
            # store params for final retrain (we'll retrain anyway)

    # Retrain on full data with best_lr
    ord_mean = X_all[:, ordinal_idx].mean(axis=0).astype(np.float32) if ordinal_idx else np.zeros(0, np.float32)
    ord_std = X_all[:, ordinal_idx].std(axis=0).astype(np.float32) if ordinal_idx else np.zeros(0, np.float32)
    ord_std[ord_std == 0] = 1.0

    rng = np.random.default_rng(SEED)
    emb = [rng.normal(0, 0.01, (256, E)).astype(np.float32) for _ in cat_idx]
    input_dim = len(ordinal_idx) + len(cat_idx) * E
    W = H if H else C
    W1 = (rng.uniform(-1, 1, (input_dim, W)) * math.sqrt(6.0 / input_dim)).astype(np.float32)
    b1 = np.zeros(W, np.float32)
    if H:
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W2 = b2 = None
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_all))
    for _ in range(epochs):
        t = train_epoch(X_all, y_all, ordinal_idx, cat_idx, ord_mean, ord_std,
                        emb, W1, b1, W2, b2, H, C, rng, state, t, best_lr, L2, BATCH)

    # Build per-byte contribution tables T[d][256][W]
    T_list = []
    off = 0
    for j in range(d):
        if j in ordinal_idx:
            o = ordinal_idx.index(j)
            enc = ((np.arange(256, dtype=np.float32) - ord_mean[o]) / ord_std[o])[:, None]  # (256,1)
            Tj = enc @ W1[off:off+1, :]  # (256, W)
            off += 1
        else:
            k = cat_idx.index(j)
            Emb = emb[k]  # (256, E)
            Tj = Emb @ W1[off:off+E, :]  # (256, W)
            off += E
        T_list.append(Tj)
    T = np.stack(T_list, axis=0).astype("<f4")  # (d, 256, W)

    # Write weights.bin
    out = struct.pack("<4i", 0x454D424C, d, H, C)
    out += T.tobytes()
    out += b1.astype("<f4").tobytes()
    if H:
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Weights format: magic 0x454D424C, d, H, C; float32 T[d][256][W], b1[W];
 * if H: float32 W2[H][C], b2[C] (W = H, or C for linear). */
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
    if (nw < 16 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);
    float *sc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *logits = acc;
        if (H) {
            for (int c = 0; c < C; c++) sc[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) sc[c] += h * W2[(long)u * C + c];
            }
            logits = sc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```