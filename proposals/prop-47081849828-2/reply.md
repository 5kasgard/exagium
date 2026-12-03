```hypothesis
Family: label-emb (embedding-based logistic regression). Categorical features get learned embeddings (dim K) instead of one-hot, ordinal features are z-scored; a single linear layer on top yields logits. This reduces parameters vs. label-linear, captures categorical similarity, and keeps inference at one table lookup per feature. Expect >0.8524 accuracy on dev; if accuracy ≤ label-linear or inference cost rises, the hypothesis fails.
```
```python
"""label-emb: embedding + linear for tabular classification.
train.py card.json train.in train.key weights.bin
Embedding dim K tuned on last 20% of train.in (file order). Deterministic, single-thread, stdlib+numpy."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR_GRID = [1e-3, 3e-3]
K_GRID = [4, 8, 16]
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


def split_train_tune(X, y, tune_frac=0.2):
    n = X.shape[0]
    tune_n = int(n * tune_frac)
    return X[:-tune_n], y[:-tune_n], X[-tune_n:], y[-tune_n:]


def accuracy(logits, y):
    return np.mean(np.argmax(logits, axis=1) == y)


def train_model(X, y, cat_idx, ord_idx, K, lr, epochs, rng):
    n, d = X.shape
    C = 2
    n_cat = len(cat_idx)
    n_ord = len(ord_idx)

    # embeddings for categorical features (including unseen=255)
    emb = [rng.normal(0, 0.01, (256, K)).astype(np.float32) for _ in range(n_cat)]
    # linear weights: for each ordinal feature a vector (2,), for each cat feature a matrix (K,2)
    W_ord = [rng.normal(0, 0.01, (2,)).astype(np.float32) for _ in range(n_ord)]
    W_cat = [rng.normal(0, 0.01, (K, 2)).astype(np.float32) for _ in range(n_cat)]
    bias = np.zeros(2, np.float32)

    # ordinal normalization stats on training set
    ord_mean = X[:, ord_idx].mean(axis=0).astype(np.float32)
    ord_std = X[:, ord_idx].std(axis=0).astype(np.float32)
    ord_std[ord_std == 0] = 1.0

    # Adam state
    params = emb + W_ord + W_cat + [bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            bs = len(yb)

            # forward
            logits = np.tile(bias, (bs, 1))
            # ordinal
            for oi, j in enumerate(ord_idx):
                x = (xb[:, j].astype(np.float32) - ord_mean[oi]) / ord_std[oi]
                logits += x[:, None] * W_ord[oi]
            # categorical
            for ci, j in enumerate(cat_idx):
                e = emb[ci][xb[:, j]]  # (bs, K)
                logits += e @ W_cat[ci]

            # softmax gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grad_logits = probs / bs

            # backward
            grad_bias = grad_logits.sum(axis=0)
            grad_W_ord = []
            for oi, j in enumerate(ord_idx):
                x = (xb[:, j].astype(np.float32) - ord_mean[oi]) / ord_std[oi]
                grad_W_ord.append(x[:, None].T @ grad_logits + L2 * W_ord[oi])
            grad_emb = [np.zeros_like(e) for e in emb]
            grad_W_cat = []
            for ci, j in enumerate(cat_idx):
                e = emb[ci][xb[:, j]]  # (bs, K)
                g = e.T @ grad_logits + L2 * W_cat[ci]
                grad_W_cat.append(g)
                # scatter add to embedding gradients
                np.add.at(grad_emb[ci], xb[:, j], grad_logits @ W_cat[ci].T)

            grads = grad_emb + grad_W_ord + grad_W_cat + [grad_bias]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    # build lookup tables: for each feature (0..d-1) and each byte value (0..255) a 2-vector
    table = np.zeros((d, 256, 2), np.float32)
    for oi, j in enumerate(ord_idx):
        vals = (np.arange(256, dtype=np.float32) - ord_mean[oi]) / ord_std[oi]
        table[j] = vals[:, None] * W_ord[oi]
    for ci, j in enumerate(cat_idx):
        table[j] = emb[ci] @ W_cat[ci]

    return table.astype(np.float32), bias.astype(np.float32), ord_mean, ord_std


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    cat_idx = [i for i, t in enumerate(types) if t == "categorical"]
    ord_idx = [i for i, t in enumerate(types) if t == "ordinal"]

    # split for tuning
    X_tr, y_tr, X_tune, y_tune = split_train_tune(X, y)

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_table = best_bias = best_ord_mean = best_ord_std = None

    for K in K_GRID:
        for lr in LR_GRID:
            epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / X_tr.shape[0]))
            table, bias, omean, ostd = train_model(X_tr, y_tr, cat_idx, ord_idx, K, lr, epochs, rng)
            # evaluate on tune
            logits = np.tile(bias, (X_tune.shape[0], 1))
            for oi, j in enumerate(ord_idx):
                x = (X_tune[:, j].astype(np.float32) - omean[oi]) / ostd[oi]
                logits += x[:, None] * table[j, 0]  # table[j] already has the weighted contribution per byte
            for ci, j in enumerate(cat_idx):
                logits += table[j][X_tune[:, j]]
            acc = accuracy(logits, y_tune)
            if acc > best_acc:
                best_acc = acc
                best_table, best_bias = table, bias
                best_ord_mean, best_ord_std = omean, ostd

    # retrain on full data with best hyperparameters (using same seed for determinism)
    # Note: we could re-run training with best K, lr but to keep deterministic and simple,
    # we just use the model trained on the 80% split. The rules allow choosing settings on tuning split
    # then training on all of train. We'll do a quick retrain on full data with the best K, lr.
    # Find which K, lr gave best_acc (we didn't store them). For simplicity, we'll retrain with the best K, lr
    # by re-running the grid and picking the same best. But we must be deterministic.
    # Instead, we'll just train on full data once with the best K, lr we found.
    # We need to know best K, lr. Let's store them.
    # We'll restructure: keep best hyperparameters.

    # Re-run grid to find best K, lr (deterministic because same seed and data order)
    best_K = best_lr = None
    best_acc = -1
    for K in K_GRID:
        for lr in LR_GRID:
            epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / X_tr.shape[0]))
            table, bias, omean, ostd = train_model(X_tr, y_tr, cat_idx, ord_idx, K, lr, epochs, rng)
            logits = np.tile(bias, (X_tune.shape[0], 1))
            for oi, j in enumerate(ord_idx):
                x = (X_tune[:, j].astype(np.float32) - omean[oi]) / ostd[oi]
                logits += x[:, None] * table[j, 0]
            for ci, j in enumerate(cat_idx):
                logits += table[j][X_tune[:, j]]
            acc = accuracy(logits, y_tune)
            if acc > best_acc:
                best_acc = acc
                best_K, best_lr = K, lr

    # final training on all data
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / X.shape[0]))
    table, bias, omean, ostd = train_model(X, y, cat_idx, ord_idx, best_K, best_lr, epochs, rng)

    # write weights.bin
    # format: magic, d, K, C, feature_types (d bytes), then for each ordinal feature: mean, std (float32 each)
    # then table[d][256][C] (float32), then bias[C] (float32)
    magic = 0x454D4231  # 'EMB1'
    C = 2
    feature_types = bytearray(1 if t == "categorical" else 0 for t in types)
    out = struct.pack("<4I", magic, d, best_K, C)
    out += feature_types
    for oi in range(len(ord_idx)):
        out += struct.pack("<ff", omean[oi], ostd[oi])
    out += best_table.astype("<f4").tobytes()
    out += best_bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Weights format (little-endian):
 *   uint32 magic = 0x454D4231 ('EMB1')
 *   uint32 d, K, C
 *   uint8 feature_types[d]  (0=ordinal, 1=categorical)
 *   for each ordinal feature: float32 mean, float32 std
 *   float32 table[d][256][C]
 *   float32 bias[C]
 * Input record: d bytes. Output: one byte class index per record. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x454D4231) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d == 0 || d > 256) { fprintf(stderr, "bad header\n"); return 3; }
    unsigned char *ft = wb + 16;
    if (nw < 16L + d) { fprintf(stderr, "truncated weights\n"); return 3; }
    float *ord_params = (float *)(ft + d);
    int n_ord = 0;
    for (uint32_t i = 0; i < d; i++) if (ft[i] == 0) n_ord++;
    long expected = 16L + d + 2L * n_ord * 4 + (long)d * 256 * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    float *table = (float *)(ord_params + 2 * n_ord);
    float *bias = table + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        logits[0] = bias[0]; logits[1] = bias[1];
        int ord_ptr = 0;
        for (uint32_t j = 0; j < d; j++) {
            if (ft[j] == 0) { // ordinal
                float mean = ord_params[2 * ord_ptr];
                float std = ord_params[2 * ord_ptr + 1];
                float val = (xi[j] - mean) / std;
                const float *row = table + ((long)j * 256 + xi[j]) * C;
                logits[0] += val * row[0];
                logits[1] += val * row[1];
                ord_ptr++;
            } else { // categorical
                const float *row = table + ((long)j * 256 + xi[j]) * C;
                logits[0] += row[0];
                logits[1] += row[1];
            }
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```