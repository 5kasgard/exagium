```hypothesis
We propose a Factorization Machine (FM) family "label-fm". FM captures pairwise feature interactions via a low-rank latent space, which is effective for tabular data with mixed categorical and ordinal features. It should outperform linear models on Adult because interactions between categorical features (e.g., education and occupation) are predictive. If it does not beat label-linear on dev accuracy, it would indicate that the feature interactions are not sufficiently captured by the chosen latent dimension or that the linear model is already near-optimal for this dataset.
```

```python
"""Factorization Machine family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes ordinal as z-scored continuous, categorical as one-hot over training values.
Trains FM with logistic loss using Adam. Exports per-byte lookup tables for fast inference.
Magic 0x464D4C31, d, k, w0, then table[d][256][1+2*k] float32 (linear, vec, vec_sq)."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split (last 20% of train.in)
K_VALUES = [4, 8]
LR_VALUES = [0.01, 0.03]
L2_VALUES = [1e-4, 1e-5]
BATCH = 64
SAMPLES = 600000
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_encoding(card, X):
    """Return encoders and design matrix Z (n x D)."""
    d = card["input"]["bytes"]
    enc = []          # per feature: for ordinal: (mu, sd), for categorical: (vals, col_map)
    col_starts = []   # start column index for each feature
    col = 0
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(("ordinal", mu, sd, col))
            col += 1
        else:
            vals = np.unique(X[:, j])
            col_map = {int(v): i for i, v in enumerate(vals)}
            enc.append(("categorical", vals, col_map, col))
            col += len(vals)
        col_starts.append(col)
    D = col
    n = X.shape[0]
    Z = np.zeros((n, D), dtype=np.float32)
    for j in range(d):
        typ = enc[j][0]
        if typ == "ordinal":
            _, mu, sd, c = enc[j]
            Z[:, c] = (X[:, j] - mu) / sd
        else:
            _, vals, col_map, c0 = enc[j]
            for i in range(n):
                b = int(X[i, j])
                if b in col_map:
                    Z[i, c0 + col_map[b]] = 1.0
    return enc, Z

def fm_forward(Z, w0, w, V):
    """Z: (n, D), w: (D,), V: (D, k) -> scores (n,)"""
    linear = w0 + Z @ w
    ZV = Z @ V                     # (n, k)
    ZV2 = Z @ (V * V)              # (n, k)
    inter = 0.5 * np.sum(ZV * ZV - ZV2, axis=1)
    return linear + inter

def fm_gradients(Z, y, w0, w, V, L2):
    """Return gradients for w0, w, V."""
    n = Z.shape[0]
    scores = fm_forward(Z, w0, w, V)
    p = 1.0 / (1.0 + np.exp(-scores))
    diff = p - y                   # (n,)
    # linear gradients
    gw0 = diff.sum()
    gw = Z.T @ diff + L2 * w
    # interaction gradients
    ZV = Z @ V                     # (n, k)
    Z2 = Z * Z
    # dL/dV = Z.T @ (diff[:,None] * ZV) - Z2.T @ (diff[:,None] * V) + L2 * V
    gV = Z.T @ (diff[:, None] * ZV) - Z2.T @ (diff[:, None] * V) + L2 * V
    return gw0, gw, gV

def train_fm(Z_tr, y_tr, Z_va, y_va, k, lr, L2, epochs, seed):
    """Train FM on train, return best (w0, w, V) by validation accuracy."""
    n, D = Z_tr.shape
    rng = np.random.default_rng(seed)
    w0 = 0.0
    w = np.zeros(D, np.float32)
    V = (rng.normal(0, 0.01, (D, k))).astype(np.float32)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    t = 0
    best_acc = -1.0
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Z_batch = Z_tr[idx]
            y_batch = y_tr[idx]
            gw0, gw, gV = fm_gradients(Z_batch, y_batch, w0, w, V, L2)
            t += 1
            # Adam update
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * gV * gV
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            m_V_hat = m_V / (1 - beta1 ** t)
            v_V_hat = v_V / (1 - beta2 ** t)
            w0 -= lr * m_w0_hat / (np.sqrt(v_w0_hat) + eps)
            w -= lr * m_w_hat / (np.sqrt(v_w_hat) + eps)
            V -= lr * m_V_hat / (np.sqrt(v_V_hat) + eps)
        # validation accuracy
        scores_va = fm_forward(Z_va, w0, w, V)
        pred_va = (scores_va > 0).astype(np.int64)
        acc = (pred_va == y_va).mean()
        if acc > best_acc:
            best_acc = acc
            best_params = (w0.copy(), w.copy(), V.copy())
    return best_params, best_acc

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(0.8 * n)
    idx_tr, idx_va = np.arange(split), np.arange(split, n)
    enc, Z = build_encoding(card, X)
    Z_tr, y_tr = Z[idx_tr], y[idx_tr]
    Z_va, y_va = Z[idx_va], y[idx_va]
    max_epochs = min(100, math.ceil(SAMPLES / len(idx_tr)))
    # Grid search on tuning split
    best_acc = -1.0
    best_hp = None
    best_params = None
    for i, k in enumerate(K_VALUES):
        for lr in LR_VALUES:
            for L2 in L2_VALUES:
                params, acc = train_fm(Z_tr, y_tr, Z_va, y_va, k, lr, L2, max_epochs, SEED + i * 100)
                if acc > best_acc:
                    best_acc = acc
                    best_hp = (k, lr, L2)
                    best_params = params
    print(f"Best hyperparams: k={best_hp[0]}, lr={best_hp[1]}, L2={best_hp[2]}, val_acc={best_acc:.4f}", file=sys.stderr)
    # Retrain on full data
    k, lr, L2 = best_hp
    full_epochs = min(100, math.ceil(SAMPLES / n))
    (w0, w, V), _ = train_fm(Z, y, Z, y, k, lr, L2, full_epochs, SEED)
    # Build lookup table: for each feature j and byte value b, store (linear, vec[k], vec_sq[k])
    d = card["input"]["bytes"]
    table = np.zeros((d, 256, 1 + 2 * k), dtype=np.float32)
    for j in range(d):
        typ = enc[j][0]
        if typ == "ordinal":
            _, mu, sd, c = enc[j]
            wj = w[c]
            Vj = V[c]
            for b in range(256):
                z = (b - mu) / sd
                table[j, b, 0] = wj * z
                table[j, b, 1:1+k] = Vj * z
                table[j, b, 1+k:1+2*k] = (Vj * z) ** 2
        else:
            _, vals, col_map, c0 = enc[j]
            for b in range(256):
                if b in col_map:
                    c = c0 + col_map[b]
                    table[j, b, 0] = w[c]
                    table[j, b, 1:1+k] = V[c]
                    table[j, b, 1+k:1+2*k] = V[c] ** 2
                else:
                    # unseen -> zeros
                    pass
    # Write weights.bin
    magic = 0x464D4C31  # 'FML1'
    out = struct.pack("<4i", magic, d, k, 2)  # C=2 for compatibility, but we use binary threshold
    out += struct.pack("<f", w0)
    out += table.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class index (0 or 1).
 * Weights format: int32 magic(0x464D4C31), d, k, C; float32 w0; float32 table[d][256][1+2*k] */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || k < 1 || k > 64 || d != 14) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + 4L * d * 256 * (1 + 2 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *w0 = (const float *)(hd + 4);
    const float *table = w0 + 1;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t klen; const unsigned char *xi = next_rec(x, nx, &pos, &klen);
        if ((int)klen != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, klen, d); return 3; }
        float sum_linear = *w0;
        float sum_v[64] = {0};
        float sum_v_sq[64] = {0};
        for (int j = 0; j < d; j++) {
            const float *row = table + ((long)j * 256 + xi[j]) * (1 + 2 * k);
            sum_linear += row[0];
            for (int f = 0; f < k; f++) {
                sum_v[f] += row[1 + f];
                sum_v_sq[f] += row[1 + k + f];
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < k; f++) {
            inter += sum_v[f] * sum_v[f] - sum_v_sq[f];
        }
        float score = sum_linear + 0.5f * inter;
        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```