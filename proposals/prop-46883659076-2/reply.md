```hypothesis
Family: label-fm (factorization machine). It models pairwise feature interactions via low-rank latent vectors, which should capture non-linearities in tabular data better than linear models. With only 14 features per example, inference is fast (O(d*f)). If dev accuracy does not exceed label-linear (0.8524) or inference cost exceeds label-linear significantly, the hypothesis fails.
```

```python
"""Factorization machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes ordinal as normalized float, categorical as one-hot over training values.
Trains FM with logistic loss using Adam; chooses factor dim f and lr on last 20% of train.
Exports per-byte lookup tables: int32 magic 0x464D4C31, d, f, C; float32 bias;
for each column: float32 linear[256], float32 latent[256*f]."""
import json, math, struct, sys

import numpy as np

SEED = 1
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

# hyperparameter grid for tuning
F_GRID = [4, 8, 16]
LR_GRID = [1e-3, 3e-3, 1e-2]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode_columns(card, X):
    """Return list of encoding matrices E_j (256, dim_j) and total dim k."""
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None]  # (256,1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float64)
            E[vals, np.arange(len(vals))] = 1.0
        enc.append(E.astype(np.float32))
    return enc


def build_dense(X, enc):
    """Concatenate encoded columns to dense matrix Z (n, k)."""
    return np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)


def fm_logits(Z, w, V, bias):
    """Compute logits for batch Z (B, k)."""
    linear = Z @ w + bias
    ZV = Z @ V                     # (B, f)
    Z_sq = Z * Z
    V_sq = V * V
    interaction = 0.5 * np.sum(ZV * ZV - Z_sq @ V_sq, axis=1)
    return linear + interaction


def fm_gradients(Z, y, w, V, bias, lr, l2, state, t):
    """Adam update for one batch. Returns updated params and state."""
    B = Z.shape[0]
    # forward
    linear = Z @ w + bias
    ZV = Z @ V
    Z_sq = Z * Z
    V_sq = V * V
    interaction = 0.5 * np.sum(ZV * ZV - Z_sq @ V_sq, axis=1)
    logits = linear + interaction
    # logistic gradient
    p = 1.0 / (1.0 + np.exp(-logits))
    g = (p - y) / B                # (B,)
    # gradients
    grad_bias = g.sum()
    grad_w = Z.T @ g + l2 * w
    # dV = Z^T (g * ZV) - (Z^2)^T (g * V)
    g_col = g[:, None]
    term1 = Z.T @ (g_col * ZV)     # (k, f)
    term2 = Z_sq.T @ (g_col * V)   # (k, f)
    grad_V = term1 - term2 + l2 * V
    # Adam update
    t += 1
    params = [w, V, np.array([bias])]
    grads = [grad_w, grad_V, np.array([grad_bias])]
    for i, (p, gr) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= 0.9; m += 0.1 * gr
        v *= 0.999; v += 0.001 * gr * gr
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params[0], params[1], params[2][0], state, t


def train_fm(Z, y, f, lr, l2, batch, max_epochs, seed):
    """Train FM on (Z, y), return w, V, bias."""
    n, k = Z.shape
    rng = np.random.default_rng(seed)
    w = (rng.uniform(-1, 1, k) * math.sqrt(6.0 / k)).astype(np.float32)
    V = (rng.uniform(-1, 1, (k, f)) * math.sqrt(6.0 / (k + f))).astype(np.float32)
    bias = np.float32(0.0)
    state = [
        (np.zeros_like(w), np.zeros_like(w)),
        (np.zeros_like(V), np.zeros_like(V)),
        (np.zeros(1, np.float32), np.zeros(1, np.float32))
    ]
    t = 0
    epochs = min(max_epochs, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            w, V, bias, state, t = fm_gradients(Z[idx], y[idx], w, V, bias, lr, l2, state, t)
    return w, V, bias


def accuracy(Z, y, w, V, bias):
    logits = fm_logits(Z, w, V, bias)
    preds = (logits > 0).astype(np.int64)
    return np.mean(preds == y)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    # split: last 20% for tuning
    split = int(n * 0.8)
    idx_train = np.arange(split)
    idx_tune = np.arange(split, n)

    enc = encode_columns(card, X)
    Z = build_dense(X, enc)

    # hyperparameter tuning
    best_acc = -1.0
    best_f = F_GRID[0]
    best_lr = LR_GRID[0]
    for f in F_GRID:
        for lr in LR_GRID:
            w, V, bias = train_fm(Z[idx_train], y[idx_train], f, lr, L2, BATCH, MAX_EPOCHS, SEED + f * 1000 + int(lr * 10000))
            acc = accuracy(Z[idx_tune], y[idx_tune], w, V, bias)
            if acc > best_acc:
                best_acc = acc
                best_f = f
                best_lr = lr

    # final training on all data
    w, V, bias = train_fm(Z, y, best_f, best_lr, L2, BATCH, MAX_EPOCHS, SEED)

    # build per-byte lookup tables
    linear_tables = []
    latent_tables = []
    off = 0
    for E in enc:
        dim = E.shape[1]
        w_j = w[off:off + dim]
        V_j = V[off:off + dim]
        linear_tables.append(E @ w_j)                     # (256,)
        latent_tables.append(E @ V_j)                     # (256, f)
        off += dim

    # write weights.bin
    f = best_f
    magic = 0x464D4C31  # 'FML1'
    header = struct.pack("<4i", magic, d, f, C)
    out = header + struct.pack("<f", bias)
    for j in range(d):
        out += linear_tables[j].astype("<f4").tobytes()
        out += latent_tables[j].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index 0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], f = hd[2], C = hd[3];
    if (C != 2 || f < 1 || f > 256 || d < 1 || d > 256) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 16 + 4 + (long)d * 256 * 4 * (1 + f);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *latent = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = calloc(f, sizeof(float));
    float *sum_V_sq = calloc(f, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear_sum = bias;
        memset(sum_V, 0, f * sizeof(float));
        memset(sum_V_sq, 0, f * sizeof(float));

        for (int j = 0; j < d; j++) {
            unsigned char b = xi[j];
            linear_sum += linear[(long)j * 256 + b];
            const float *lv = latent + ((long)j * 256 + b) * f;
            for (int u = 0; u < f; u++) {
                float v = lv[u];
                sum_V[u] += v;
                sum_V_sq[u] += v * v;
            }
        }

        float interaction = 0.0f;
        for (int u = 0; u < f; u++) {
            interaction += sum_V[u] * sum_V[u] - sum_V_sq[u];
        }
        interaction *= 0.5f;

        float logit = linear_sum + interaction;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```