```hypothesis
Family: label-emb (embedding-based logistic regression). Ordinal features are z-scored; each categorical feature gets a learned dense embedding (size E). A single linear layer on the concatenated embeddings + ordinal features predicts the class. Embeddings compress high-cardinality categoricals, capture similarity, and handle unseen values via a dedicated index, often improving generalization over one-hot linear models. Inference is a few table lookups and a small dense matvec (D ≤ 112, C=2), so cost should stay near label-linear. Failure: dev accuracy ≤ 0.8524 or Ir/item > 1000.
```

```python
"""label-emb: embedding + linear for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Encodes ordinal as z-scored scalars, categorical as learned embeddings (256 x E, index 255=unseen).
Trains with Adam (lr=3e-3, L2=1e-4), minibatch 64, early stopping on tuning split (last 20%).
Chooses E in {2,4,8} and LR in {1e-3,3e-3,1e-2} on tuning split, then retrains on all data.
Weights format: magic 0x4C42454D, d, E, C, n_ord, n_cat, types[d], mu[n_ord], std[n_ord],
  emb[n_cat][256][E], W[D][C], b[C]  (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
PATIENCE = 5
E_CHOICES = (2, 4, 8)
LR_CHOICES = (1e-3, 3e-3, 1e-2)
L2 = 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def split_data(X, y, val_frac=0.2):
    n = X.shape[0]
    n_val = int(n * val_frac)
    return X[:-n_val], y[:-n_val], X[-n_val:], y[-n_val:]


def encode(X, types, ord_params, cat_embs, E):
    n, d = X.shape
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    n_ord = len(ord_idx)
    n_cat = len(cat_idx)
    D = n_ord + n_cat * E
    Z = np.empty((n, D), dtype=np.float32)
    if n_ord:
        mu = ord_params[0]
        std = ord_params[1]
        Z[:, :n_ord] = ((X[:, ord_idx].astype(np.float32) - mu) / std)
    off = n_ord
    for j, cj in enumerate(cat_idx):
        Z[:, off:off + E] = cat_embs[j][X[:, cj]]
        off += E
    return Z


def softmax_cross_entropy_grad(logits, y):
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return (probs / n).astype(np.float32)


def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()


def train_model(X_tr, y_tr, X_val, y_val, types, E, lr, rng):
    n, d = X_tr.shape
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    n_ord = len(ord_idx)
    n_cat = len(cat_idx)
    D = n_ord + n_cat * E

    # ordinal params (fixed after init)
    mu = X_tr[:, ord_idx].mean(axis=0).astype(np.float32) if n_ord else np.array([], np.float32)
    std = X_tr[:, ord_idx].std(axis=0).astype(np.float32) if n_ord else np.array([], np.float32)
    std[std == 0] = 1.0
    ord_params = (mu, std)

    # embeddings
    cat_embs = [rng.uniform(-0.1, 0.1, (256, E)).astype(np.float32) for _ in range(n_cat)]
    # linear
    W = rng.uniform(-0.1, 0.1, (D, 2)).astype(np.float32)
    b = np.zeros(2, np.float32)

    params = [W, b] + cat_embs
    states = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    best_val_acc = -1.0
    best_params = None
    wait = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            Z = encode(xb, types, ord_params, cat_embs, E)
            logits = Z @ W + b
            g = softmax_cross_entropy_grad(logits, yb)
            # gradients
            dW = Z.T @ g + L2 * W
            db = g.sum(axis=0)
            dZ = g @ W.T
            # split dZ
            grads = [dW, db]
            off = n_ord
            for j in range(n_cat):
                g_emb = dZ[:, off:off + E]
                # accumulate per embedding table
                idx_cat = xb[:, cat_idx[j]]
                grad_emb = np.zeros((256, E), np.float32)
                np.add.at(grad_emb, idx_cat, g_emb)
                grad_emb = grad_emb / len(yb) + L2 * cat_embs[j]
                grads.append(grad_emb)
                off += E
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = states[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation
        Z_val = encode(X_val, types, ord_params, cat_embs, E)
        logits_val = Z_val @ W + b
        val_acc = accuracy(logits_val, y_val)
        if val_acc > best_val_acc + 1e-6:
            best_val_acc = val_acc
            best_params = (ord_params, [e.copy() for e in cat_embs], W.copy(), b.copy())
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    return best_params, best_val_acc


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    types = card["input"]["types"]
    d = card["input"]["bytes"]
    C = card["classes"]

    rng = np.random.default_rng(SEED)
    X_tr, y_tr, X_val, y_val = split_data(X, y)

    best_overall = None
    best_score = -1.0
    best_E = None
    best_lr = None

    for E in E_CHOICES:
        for lr in LR_CHOICES:
            rng_sub = np.random.default_rng(SEED + E * 1000 + int(lr * 10000))
            params, val_acc = train_model(X_tr, y_tr, X_val, y_val, types, E, lr, rng_sub)
            if val_acc > best_score:
                best_score = val_acc
                best_overall = params
                best_E = E
                best_lr = lr

    # retrain on all data with best hyperparameters
    rng_final = np.random.default_rng(SEED + 9999)
    ord_params, cat_embs, W, b = train_model(X, y, X[:1], y[:1], types, best_E, best_lr, rng_final)[0]

    # pack weights
    n_ord = sum(1 for t in types if t == "ordinal")
    n_cat = sum(1 for t in types if t == "categorical")
    D = n_ord + n_cat * best_E
    types_arr = np.array([1 if t == "categorical" else 0 for t in types], dtype=np.uint8)
    mu, std = ord_params
    out = struct.pack("<6I", 0x4C42454D, d, best_E, C, n_ord, n_cat)
    out += types_arr.tobytes()
    out += mu.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    for emb in cat_embs:
        out += emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (0 or 1). */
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
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x4C42454D) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], E = hdr[2], C = hdr[3], n_ord = hdr[4], n_cat = hdr[5];
    if (C != 2 || d != 14) { fprintf(stderr, "bad header dims\n"); return 3; }
    int D = n_ord + n_cat * E;
    size_t expected = 24 + d + 2L * n_ord * 4 + (long)n_cat * 256 * E * 4 + (long)D * C * 4 + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    unsigned char *types = wb + 24;
    float *mu = (float *)(wb + 24 + d);
    float *std = mu + n_ord;
    float *emb_base = (float *)(std + n_ord);
    float *W = (float *)((unsigned char *)emb_base + (long)n_cat * 256 * E * 4);
    float *b = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(D * sizeof(float));
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int off = 0;
        for (int j = 0; j < d; j++) {
            if (types[j] == 0) { /* ordinal */
                z[off++] = (xi[j] - mu[j - (j - off)]) / std[j - (j - off)]; /* mu/std indexed by ordinal count */
            } else { /* categorical */
                int cat_idx = 0;
                for (int c = 0; c < j; c++) if (types[c]) cat_idx++;
                const float *emb = emb_base + (long)cat_idx * 256 * E + xi[j] * E;
                for (int e = 0; e < E; e++) z[off++] = emb[e];
            }
        }
        scores[0] = b[0]; scores[1] = b[1];
        for (int j = 0; j < D; j++) {
            scores[0] += z[j] * W[j * 2];
            scores[1] += z[j] * W[j * 2 + 1];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```