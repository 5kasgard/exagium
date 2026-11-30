```hypothesis
Family: label-emb-mlp (embedding + one-hidden-layer MLP).
Why: Adult has 8 categorical columns; one-hot expands them widely. Learned embeddings (size 8) compress categories, allow the hidden layer (32 ReLUs) to model interactions with far fewer parameters than label-mlp16. Inference stays fast because we precompute per-byte contributions to the hidden layer (same format as label-linear). Expect >0.8524 dev accuracy at ~1000 Ir/item.
Failure: dev accuracy ≤ 0.8524 or Ir/item > 2000.
```

```python
"""label-emb-mlp: categorical embeddings + one ReLU layer.
train.py  card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# hyper-parameter grid searched on the last 20% of train.in (file order)
E_CHOICES = [4, 8]          # embedding size
H_CHOICES = [16, 32, 64]    # hidden units
SEED = 1
LR, L2, BATCH = 3e-3, 1e-4, 64
SAMPLES, MAX_EPOCHS = 600_000, 100
TUNE_EPOCHS = 30            # epochs for grid search

rng = np.random.default_rng(SEED)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def adam_step(params, grads, state, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= beta1; m += (1 - beta1) * g
        v *= beta2; v += (1 - beta2) * g * g
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)

def softmax_grad(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)

def train_mlp(X_tr, y_tr, X_va, y_va, cat_cols, ord_cols, cat_maps, ord_stats, E, H, epochs):
    C = 2
    n_tr = X_tr.shape[0]
    # build embedding matrices
    emb = [rng.uniform(-1, 1, (len(cat_maps[j]) + 1, E)).astype(np.float32) * math.sqrt(6.0 / (len(cat_maps[j]) + 1))
           for j in cat_cols]
    # first layer weights: input_dim = len(ord_cols) + len(cat_cols)*E
    d_in = len(ord_cols) + len(cat_cols) * E
    W1 = (rng.uniform(-1, 1, (d_in, H)) * math.sqrt(6.0 / d_in)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # precompute normalized ordinal for train and valid
    X_tr_ord = (X_tr[:, ord_cols].astype(np.float32) - ord_stats['mean']) / ord_stats['std']
    X_va_ord = (X_va[:, ord_cols].astype(np.float32) - ord_stats['mean']) / ord_stats['std']

    for _ in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            xb = X_tr[idx]
            yb = y_tr[idx]
            # embed categorical
            cat_emb = []
            for ci, j in enumerate(cat_cols):
                indices = xb[:, j].astype(np.int32)
                indices = np.where(indices < len(cat_maps[j]), indices, len(cat_maps[j]))  # unseen -> last row
                cat_emb.append(emb[ci][indices])
            if cat_emb:
                Z = np.concatenate([X_tr_ord[idx]] + cat_emb, axis=1)
            else:
                Z = X_tr_ord[idx]
            # forward
            a = Z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # gradient
            g = softmax_grad(logits, yb)
            gh = (g @ W2.T) * (a > 0)
            grads = [Z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            adam_step(params, grads, state, t, LR)
    # validation accuracy
    cat_emb_va = []
    for ci, j in enumerate(cat_cols):
        indices = X_va[:, j].astype(np.int32)
        indices = np.where(indices < len(cat_maps[j]), indices, len(cat_maps[j]))
        cat_emb_va.append(emb[ci][indices])
    Z_va = np.concatenate([X_va_ord] + cat_emb_va, axis=1) if cat_emb_va else X_va_ord
    a_va = Z_va @ W1 + b1
    h_va = np.maximum(a_va, 0)
    logits_va = h_va @ W2 + b2
    preds = logits_va.argmax(axis=1)
    acc = (preds == y_va).mean()
    return acc, (emb, W1, b1, W2, b2)

def build_T(emb, W1, b1, cat_cols, ord_cols, cat_maps, ord_stats, d, H):
    """Return T[d][256][H] as float32 array."""
    T = np.zeros((d, 256, H), np.float32)
    # ordinal columns
    for oi, j in enumerate(ord_cols):
        mean, std = ord_stats['mean'][oi], ord_stats['std'][oi]
        w_slice = W1[oi:oi+1, :]  # (1, H)
        for v in range(256):
            x = (v - mean) / std
            T[j, v] = x * w_slice
    # categorical columns
    cat_offset = len(ord_cols)
    for ci, j in enumerate(cat_cols):
        n_cat = len(cat_maps[ci])
        w_slice = W1[cat_offset + ci*E : cat_offset + (ci+1)*E, :]  # (E, H)
        for v in range(256):
            idx = v if v < n_cat else n_cat  # unseen
            T[j, v] = emb[ci][idx] @ w_slice
    return T

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]

    # column indices
    cat_cols = [j for j, t in enumerate(types) if t == "categorical"]
    ord_cols = [j for j, t in enumerate(types) if t == "ordinal"]

    # split: last 20% for tuning
    n = len(X)
    n_tune = n // 5
    tr_idx = slice(0, n - n_tune)
    va_idx = slice(n - n_tune, n)
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_va, y_va = X[va_idx], y[va_idx]

    # compute statistics on training split only
    ord_stats = {}
    if ord_cols:
        X_tr_ord = X_tr[:, ord_cols].astype(np.float64)
        ord_stats['mean'] = X_tr_ord.mean(axis=0).astype(np.float32)
        ord_stats['std'] = X_tr_ord.std(axis=0).astype(np.float32)
        ord_stats['std'][ord_stats['std'] == 0] = 1.0
    else:
        ord_stats['mean'] = np.array([], np.float32)
        ord_stats['std'] = np.array([], np.float32)

    cat_maps = []
    for j in cat_cols:
        vals = np.unique(X_tr[:, j])
        cat_maps.append({v: i for i, v in enumerate(vals)})  # mapping value -> 0..len-1

    # grid search
    best_acc = -1.0
    best_params = None
    best_E = best_H = None
    for E in E_CHOICES:
        for H in H_CHOICES:
            acc, params = train_mlp(X_tr, y_tr, X_va, y_va, cat_cols, ord_cols, cat_maps, ord_stats, E, H, TUNE_EPOCHS)
            if acc > best_acc:
                best_acc, best_params, best_E, best_H = acc, params, E, H
    print(f"Selected E={best_E}, H={best_H}, tune_acc={best_acc:.4f}", file=sys.stderr)

    # retrain on all data with best hyperparameters
    # recompute stats on full data
    if ord_cols:
        X_ord = X[:, ord_cols].astype(np.float64)
        ord_stats['mean'] = X_ord.mean(axis=0).astype(np.float32)
        ord_stats['std'] = X_ord.std(axis=0).astype(np.float32)
        ord_stats['std'][ord_stats['std'] == 0] = 1.0
    cat_maps = []
    for j in cat_cols:
        vals = np.unique(X[:, j])
        cat_maps.append({v: i for i, v in enumerate(vals)})

    _, final_params = train_mlp(X, y, X[:1], y[:1], cat_cols, ord_cols, cat_maps, ord_stats, best_E, best_H, MAX_EPOCHS)
    emb, W1, b1, W2, b2 = final_params

    # build T table
    T = build_T(emb, W1, b1, cat_cols, ord_cols, cat_maps, ord_stats, d, best_H)

    # write weights.bin (same format as label-linear)
    magic = 0x54424C31
    H_out = best_H
    W = H_out
    header = struct.pack("<4i", magic, d, H_out, C)
    # T is (d, 256, W) -> flatten in order d, 256, W
    out = header + T.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-emb-mlp infer: identical format to label-linear (magic 0x54424C31).
 * ./infer weights.bin in.rec N  -> writes N one-byte class records to stdout. */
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