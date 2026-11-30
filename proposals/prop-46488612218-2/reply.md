```hypothesis
We propose "label-embed": per-position byte embeddings fed into a one-hidden-layer MLP.
Embeddings drastically reduce parameters vs. one-hot linear (16*256*E + (16*E)*H vs 16*256*C),
allowing a wider hidden layer for the same weight budget. This should capture pairwise
byte interactions that a linear model misses, boosting accuracy on the character-prediction
task. If dev accuracy does not exceed label-linear (0.3375) or inference cost grows
by >2×, the hypothesis fails.
```

```python
"""label-embed: per-position byte embeddings + one hidden ReLU layer.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all.
Exports weights in TBL1-like format but with magic 0x454D4244 ('EMBD')."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid (will be tuned on the tuning split)
EMBED_DIMS = [8, 16, 32]
HIDDEN_SIZES = [32, 64, 128]
LRS = [1e-3, 3e-3]
L2S = [1e-4, 1e-5]
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000
SEED = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def split_data(X, y, val_frac=0.2):
    n = X.shape[0]
    val_size = int(n * val_frac)
    idx = np.arange(n)
    # last 20% in file order
    val_idx = idx[-val_size:]
    train_idx = idx[:-val_size]
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]


def init_params(d, E, H, C, rng):
    # embeddings: (d, 256, E)
    emb = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    if H:
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        return [emb, W1, b1, W2, b2]
    else:
        return [emb, W1, b1]


def forward(params, X, H, C):
    emb, W1, b1 = params[0], params[1], params[2]
    n, d = X.shape
    E = emb.shape[2]
    # gather embeddings: (n, d, E)
    flat_idx = X.reshape(-1)  # (n*d,)
    pos_idx = np.repeat(np.arange(d), n)  # (n*d,)
    # emb[pos_idx, flat_idx] -> (n*d, E)
    emb_vecs = emb[pos_idx, flat_idx].reshape(n, d, E)
    # flatten to (n, d*E)
    flat = emb_vecs.reshape(n, d * E)
    # first layer
    pre = flat @ W1 + b1  # (n, W) where W = H if H>0 else C
    if H:
        h = np.maximum(pre, 0)
        W2, b2 = params[3], params[4]
        logits = h @ W2 + b2
    else:
        logits = pre
    return logits, flat, emb_vecs


def loss_grad(logits, y, C):
    # softmax cross-entropy gradient
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)


def train_model(X_tr, y_tr, X_val, y_val, d, E, H, C, lr, l2, rng):
    n_tr = X_tr.shape[0]
    params = init_params(d, E, H, C, rng)
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_val_acc = -1.0
    best_params = None
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
    for epoch in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, flat, emb_vecs = forward(params, xb, H, C)
            g = loss_grad(logits, yb, C)  # (batch, W)
            emb, W1, b1 = params[0], params[1], params[2]
            W = H if H else C
            # gradients
            grad_W1 = flat.T @ g + l2 * W1
            grad_b1 = g.sum(axis=0)
            # gradient wrt flat (d*E)
            g_flat = g @ W1.T  # (batch, d*E)
            # gradient wrt embeddings
            grad_emb = np.zeros_like(emb)
            # g_flat is (batch, d*E) -> reshape to (batch, d, E)
            g_emb_vecs = g_flat.reshape(xb.shape[0], d, E)
            # scatter add: for each position j, byte b, add g_emb_vecs[i, j, :]
            batch_idx = np.arange(xb.shape[0])[:, None]  # (batch, 1)
            pos_idx = np.arange(d)[None, :]  # (1, d)
            byte_idx = xb  # (batch, d)
            # We'll use a simple loop over positions for clarity (d=16 small)
            for j in range(d):
                bytes_j = xb[:, j]
                grads_j = g_emb_vecs[:, j, :]  # (batch, E)
                np.add.at(grad_emb[j], bytes_j, grads_j)
            grad_emb += l2 * emb
            grads = [grad_emb, grad_W1, grad_b1]
            if H:
                W2, b2 = params[3], params[4]
                h = np.maximum(flat @ W1 + b1, 0)
                grad_W2 = h.T @ g + l2 * W2
                grad_b2 = g.sum(axis=0)
                grads += [grad_W2, grad_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation accuracy
        val_logits, _, _ = forward(params, X_val, H, C)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val_acc


def compute_T(params, d, E, H, C):
    emb, W1 = params[0], params[1]
    W = H if H else C
    # T: (d, 256, W)
    T = np.zeros((d, 256, W), dtype=np.float32)
    for j in range(d):
        T[j] = emb[j] @ W1[j * E:(j + 1) * E]
    return T


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    X_tr, y_tr, X_val, y_val = split_data(X, y)

    rng = np.random.default_rng(SEED)
    best_config = None
    best_val_acc = -1.0
    best_params = None

    for E in EMBED_DIMS:
        for H in HIDDEN_SIZES:
            for lr in LRS:
                for l2 in L2S:
                    params, val_acc = train_model(X_tr, y_tr, X_val, y_val, d, E, H, C, lr, l2, rng)
                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        best_config = (E, H, lr, l2)
                        best_params = params

    print(f"Best config: E={best_config[0]}, H={best_config[1]}, lr={best_config[2]}, l2={best_config[3]}, val_acc={best_val_acc:.4f}", file=sys.stderr)

    # Retrain on all data with best config
    E, H, lr, l2 = best_config
    rng = np.random.default_rng(SEED)
    final_params, _ = train_model(X, y, X_val, y_val, d, E, H, C, lr, l2, rng)
    emb, W1, b1 = final_params[0], final_params[1], final_params[2]
    T = compute_T(final_params, d, E, H, C)
    W = H if H else C

    # Pack weights: magic, d, H, C, T, b1, (W2, b2)
    magic = 0x454D4244  # 'EMBD'
    out = struct.pack("<4i", magic, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    if H:
        W2, b2 = final_params[3], final_params[4]
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Weights format: magic 0x454D4244, d, H, C, T[d][256][W], b1[W], (W2[H][C], b2[C]).
 * W = H if H>0 else C. Output: one byte class per record (4-byte LE length + byte). */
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
    if (nw < 16 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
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