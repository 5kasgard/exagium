```hypothesis
We propose a Factorization Machine family, "label-fm", which models pairwise feature interactions via low-rank embeddings (dimension k). This captures non-linear relationships in the Adult dataset better than a linear model, while inference stays O(d*k) per item. We expect it to beat label-linear (0.8524) and approach label-gbdt (0.8664) with lower CPU cost than GBDT. If dev accuracy does not exceed label-linear, the family does not justify its complexity.
```

```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes ordinal as z-scored, categorical as one-hot over training values.
FM: logits = bias + linear + 0.5 * ( (sum emb)^2 - sum emb^2 ) @ W2.
Tunes k, lr, L2, epochs on last 20% of train.in, then retrains on all."""
import json, math, struct, sys

import numpy as np

SEED = 1
TUNE_FRAC = 0.2

# Hyperparameter grid for tuning
GRID = {
    'k': [4, 8, 16],
    'lr': [1e-3, 3e-3],
    'l2': [1e-4, 1e-3],
    'epochs': [20, 40],
    'batch': [256],
}


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_encoding(X, types):
    """Return list of encoding matrices E_j (256 x m_j) and total encoded dim D."""
    enc = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None]  # (256,1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
        enc.append(E.astype(np.float32))
    return enc


def encode(X, enc):
    """X (n,d) uint8 -> Z (n,D) float32 by concatenating E_j[X[:,j]]."""
    return np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)


def init_params(D, C, k, rng):
    w_lin = np.zeros((D, C), np.float32)
    V = (rng.normal(0, 0.01, (D, k))).astype(np.float32)
    W2 = np.zeros((k, C), np.float32)
    bias = np.zeros(C, np.float32)
    return w_lin, V, W2, bias


def forward(Z, w_lin, V, W2, bias):
    """Return logits (n,C), and intermediates for backward."""
    sum_emb = Z @ V                     # (n,k)
    sum_emb_sq = (Z * Z) @ (V * V)      # (n,k)
    inter = 0.5 * (sum_emb * sum_emb - sum_emb_sq)  # (n,k)
    logits = Z @ w_lin + inter @ W2 + bias
    return logits, sum_emb, sum_emb_sq, inter


def loss_grad(logits, y):
    """Softmax cross-entropy gradient dL/dlogits."""
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n


def backward(Z, dlogits, sum_emb, sum_emb_sq, inter, V, W2, l2):
    """Compute gradients for w_lin, V, W2, bias."""
    n = Z.shape[0]
    # bias
    dbias = dlogits.sum(axis=0)
    # w_lin
    dw_lin = Z.T @ dlogits + l2 * w_lin
    # W2
    dW2 = inter.T @ dlogits + l2 * W2
    # interaction gradient
    dinter = dlogits @ W2.T  # (n,k)
    # sum_emb and sum_emb_sq gradients
    dsum_emb = dinter * sum_emb
    dsum_emb_sq = -0.5 * dinter
    # V gradients
    dV = Z.T @ dsum_emb + (Z * Z).T @ (dsum_emb_sq * (2 * V)) + l2 * V
    return dw_lin, dV, dW2, dbias


def train_fm(Z, y, C, k, lr, l2, epochs, batch, rng):
    n, D = Z.shape
    w_lin, V, W2, bias = init_params(D, C, k, rng)
    # Adam state
    params = [w_lin, V, W2, bias]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            logits, sum_emb, sum_emb_sq, inter = forward(z, w_lin, V, W2, bias)
            dlogits = loss_grad(logits, yy)
            dw_lin, dV, dW2, dbias = backward(z, dlogits, sum_emb, sum_emb_sq, inter, V, W2, l2)
            grads = [dw_lin, dV, dW2, dbias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return w_lin, V, W2, bias


def accuracy(Z, y, w_lin, V, W2, bias):
    logits, _, _, _ = forward(Z, w_lin, V, W2, bias)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]
    d = card["input"]["bytes"]
    n = X.shape[0]
    tune_size = int(n * TUNE_FRAC)
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)

    rng = np.random.default_rng(SEED)

    # Build encoding on train part for tuning
    enc_train = build_encoding(X[train_idx], types)
    Z_train = encode(X[train_idx], enc_train)
    Z_tune = encode(X[tune_idx], enc_train)
    y_train = y[train_idx]
    y_tune = y[tune_idx]

    best_acc = -1
    best_cfg = None
    best_params = None

    for k in GRID['k']:
        for lr in GRID['lr']:
            for l2 in GRID['l2']:
                for epochs in GRID['epochs']:
                    for batch in GRID['batch']:
                        # Use a sub-seed for each config to keep deterministic
                        cfg_rng = np.random.default_rng(SEED + hash((k, lr, l2, epochs, batch)) % 2**32)
                        w_lin, V, W2, bias = train_fm(Z_train, y_train, C, k, lr, l2, epochs, batch, cfg_rng)
                        acc = accuracy(Z_tune, y_tune, w_lin, V, W2, bias)
                        if acc > best_acc:
                            best_acc = acc
                            best_cfg = (k, lr, l2, epochs, batch)
                            best_params = (w_lin.copy(), V.copy(), W2.copy(), bias.copy())

    print(f"Best config: k={best_cfg[0]}, lr={best_cfg[1]}, l2={best_cfg[2]}, epochs={best_cfg[3]}, batch={best_cfg[4]}, acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on all data with best config
    enc_all = build_encoding(X, types)
    Z_all = encode(X, enc_all)
    k, lr, l2, epochs, batch = best_cfg
    final_rng = np.random.default_rng(SEED + 12345)
    w_lin, V, W2, bias = train_fm(Z_all, y, C, k, lr, l2, epochs, batch, final_rng)

    # Build lookup tables for inference: for each feature j, value v -> (linear[C], emb[k])
    linear_tables = []
    emb_tables = []
    for j, E in enumerate(enc_all):
        linear_tables.append(E @ w_lin)      # (256, C)
        emb_tables.append(E @ V)             # (256, k)

    # Write weights.bin
    magic = 0x464D5F31  # 'FM_1'
    header = struct.pack("<4i", magic, d, k, C)
    out = bytearray(header)
    for j in range(d):
        out += linear_tables[j].astype("<f4").tobytes()
    for j in range(d):
        out += emb_tables[j].astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class.
 * Weights format: magic(0x464D5F31), d, k, C (int32),
 *   linear_table[d][256][C] (float32),
 *   emb_table[d][256][k] (float32),
 *   W2[k][C] (float32),
 *   bias[C] (float32). */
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
    if (nw < 16 || hd[0] != 0x464D5F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || k < 1) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected_floats = (long)d * 256 * (C + k) + (long)k * C + C;
    if (nw != 16 + expected_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *linear_table = (const float *)(hd + 4);
    const float *emb_table = linear_table + (long)d * 256 * C;
    const float *W2 = emb_table + (long)d * 256 * k;
    const float *bias = W2 + (long)k * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_linear = malloc(sizeof(float) * C);
    float *sum_emb = malloc(sizeof(float) * k);
    float *sum_emb_sq = malloc(sizeof(float) * k);
    float *inter = malloc(sizeof(float) * k);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        for (int c = 0; c < C; c++) sum_linear[c] = bias[c];
        for (int u = 0; u < k; u++) { sum_emb[u] = 0.0f; sum_emb_sq[u] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin = linear_table + ((long)j * 256 + v) * C;
            const float *emb = emb_table + ((long)j * 256 + v) * k;
            for (int c = 0; c < C; c++) sum_linear[c] += lin[c];
            for (int u = 0; u < k; u++) {
                float e = emb[u];
                sum_emb[u] += e;
                sum_emb_sq[u] += e * e;
            }
        }
        for (int u = 0; u < k; u++) {
            inter[u] = 0.5f * (sum_emb[u] * sum_emb[u] - sum_emb_sq[u]);
        }
        for (int c = 0; c < C; c++) {
            float val = sum_linear[c];
            for (int u = 0; u < k; u++) val += inter[u] * W2[(long)u * C + c];
            logits[c] = val;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```