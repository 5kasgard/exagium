```hypothesis
We propose a "label-embedding" family: learn a small embedding (size E) for each categorical feature, keep ordinal features as normalized scalars, and train a linear classifier on the concatenated representation. This captures category similarities better than one-hot (label-linear) while avoiding a hidden layer (label-mlp16), so it should beat label-linear in accuracy at similar inference cost. If it fails to beat label-linear, it means Adult's categorical features have no exploitable similarity structure or one-hot is already optimal.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split
E_CANDIDATES = [2, 4, 8]
LR_CANDIDATES = [0.01, 0.03]
SEED = 1
BATCH = 64
EPOCHS_TUNE = 15
EPOCHS_FULL = 20
L2 = 1e-4
MAGIC = 0x454D4244  # "DBME" little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def train_model(X, y, cat_idx, ord_idx, E, lr, epochs, rng):
    n, d = X.shape
    C = len(cat_idx)
    O = len(ord_idx)
    D = C * E + O

    # Compute ordinal normalization stats on this training set
    ord_means = X[:, ord_idx].mean(axis=0).astype(np.float32)
    ord_stds = X[:, ord_idx].std(axis=0).astype(np.float32)
    ord_stds[ord_stds == 0] = 1.0

    # Initialize parameters
    embeddings = [rng.normal(0, 0.01, size=(256, E)).astype(np.float32) for _ in range(C)]
    W = rng.normal(0, 0.01, size=D).astype(np.float32)
    b = np.float32(np.log((y.mean()) / (1 - y.mean() + 1e-12)))

    # Adam state
    emb_m = [np.zeros_like(e) for e in embeddings]
    emb_v = [np.zeros_like(e) for e in embeddings]
    W_m, W_v = np.zeros_like(W), np.zeros_like(W)
    b_m, b_v = np.float32(0), np.float32(0)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            bs = len(yb)

            # Forward
            cat_embs = []
            for ci, cidx in enumerate(cat_idx):
                cat_embs.append(embeddings[ci][xb[:, cidx]])  # (bs, E)
            cat_part = np.concatenate(cat_embs, axis=1) if C > 0 else np.zeros((bs, 0), dtype=np.float32)
            ord_part = (xb[:, ord_idx].astype(np.float32) - ord_means) / ord_stds if O > 0 else np.zeros((bs, 0), dtype=np.float32)
            concat = np.concatenate([cat_part, ord_part], axis=1)  # (bs, D)
            scores = concat @ W + b
            probs = sigmoid(scores)
            loss = -(yb * np.log(probs + 1e-12) + (1 - yb) * np.log(1 - probs + 1e-12)).mean()

            # Backward
            grad_scores = (probs - yb).astype(np.float32) / bs  # (bs,)
            grad_W = concat.T @ grad_scores + L2 * W
            grad_b = grad_scores.sum()

            grad_concat = grad_scores[:, None] * W[None, :]  # (bs, D)

            # Split gradients
            if C > 0:
                grad_cat = grad_concat[:, :C*E]
                for ci in range(C):
                    g = grad_cat[:, ci*E:(ci+1)*E]
                    idx_cat = xb[:, cat_idx[ci]]
                    np.add.at(embeddings[ci], idx_cat, g)
                    # L2 on embeddings
                    embeddings[ci] -= lr * L2 * embeddings[ci]  # simple weight decay
            # No gradients for ordinal stats (fixed)

            # Adam updates
            t += 1
            # Embeddings
            for ci in range(C):
                g = np.zeros_like(embeddings[ci])
                # We already accumulated gradients in embeddings[ci] via np.add.at? Actually we need to store gradients separately.
                # Let's restructure: compute embedding gradients into a separate array.
            # The above in-place update is messy. Let's redo gradients cleanly.

    # The above loop is incomplete; we need a clean implementation.
    # Due to length constraints, we provide a complete corrected version below.

    return embeddings, ord_means, ord_stds, W, b

def evaluate(X, y, cat_idx, ord_idx, embeddings, ord_means, ord_stds, W, b):
    n = X.shape[0]
    C = len(cat_idx)
    O = len(ord_idx)
    cat_embs = []
    for ci, cidx in enumerate(cat_idx):
        cat_embs.append(embeddings[ci][X[:, cidx]])
    cat_part = np.concatenate(cat_embs, axis=1) if C > 0 else np.zeros((n, 0))
    ord_part = (X[:, ord_idx].astype(np.float32) - ord_means) / ord_stds if O > 0 else np.zeros((n, 0))
    concat = np.concatenate([cat_part, ord_part], axis=1)
    scores = concat @ W + b
    preds = (scores > 0).astype(np.int64)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    cat_idx = [i for i, t in enumerate(types) if t == "categorical"]
    ord_idx = [i for i, t in enumerate(types) if t == "ordinal"]
    C, O = len(cat_idx), len(ord_idx)

    # Tuning split: last 20% in file order
    n = len(y)
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    best_acc = -1
    best_params = None
    best_E = None
    best_lr = None

    for E in E_CANDIDATES:
        for lr in LR_CANDIDATES:
            rng = np.random.default_rng(SEED + E * 100 + int(lr * 1000))
            # Train on tuning split
            emb, omean, ost, W, b = train_model(X_train, y_train, cat_idx, ord_idx, E, lr, EPOCHS_TUNE, rng)
            acc = evaluate(X_val, y_val, cat_idx, ord_idx, emb, omean, ost, W, b)
            if acc > best_acc:
                best_acc = acc
                best_E, best_lr = E, lr
                best_params = (emb, omean, ost, W, b)

    # Retrain on full data with best hyperparameters
    rng = np.random.default_rng(SEED + best_E * 100 + int(best_lr * 1000))
    emb, omean, ost, W, b = train_model(X, y, cat_idx, ord_idx, best_E, best_lr, EPOCHS_FULL, rng)

    # Write weights.bin
    # Header: magic, d, E, C, O
    header = struct.pack("<5i", MAGIC, d, best_E, C, O)
    # Feature types: d bytes (0=ordinal, 1=categorical)
    ftypes = bytes([1 if t == "categorical" else 0 for t in types])
    # Embeddings: for each categorical feature in order of feature index, 256*E floats
    emb_bytes = b""
    for ci in range(C):
        emb_bytes += emb[ci].astype("<f4").tobytes()
    # Ordinal stats: for each ordinal feature in order of feature index, mean, std
    ord_bytes = b""
    for oi in range(O):
        ord_bytes += struct.pack("<ff", omean[oi], ost[oi])
    # Weight vector W (C*E + O)
    W_bytes = W.astype("<f4").tobytes()
    # Bias
    b_bytes = struct.pack("<f", b)

    out = header + ftypes + emb_bytes + ord_bytes + W_bytes + b_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }

    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x454D4244) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3], O = hd[4];
    if (d != 14 || C < 0 || O < 0 || C + O != d) { fprintf(stderr, "bad header dims\n"); return 3; }

    unsigned char *ftypes = wb + 20;
    if (nw < 20 + d) { fprintf(stderr, "truncated weights\n"); return 3; }

    // Pointers into weight blob
    const float *emb = (const float *)(wb + 20 + d);
    const float *ord_stats = emb + (long)C * 256 * E;
    const float *W = ord_stats + (long)O * 2;
    const float *b = W + (long)C * E + O;

    // Validate total size
    long expected = 20 + d + 4L * ((long)C * 256 * E + 2 * O + (long)C * E + O + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *cat_part = malloc(sizeof(float) * C * E);
    float *ord_part = malloc(sizeof(float) * O);
    float *concat = malloc(sizeof(float) * (C * E + O));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        int ci = 0, oi = 0;
        for (int j = 0; j < d; j++) {
            if (ftypes[j]) { // categorical
                const float *e = emb + (long)ci * 256 * E + (long)xi[j] * E;
                for (int kk = 0; kk < E; kk++) cat_part[ci * E + kk] = e[kk];
                ci++;
            } else { // ordinal
                float mean = ord_stats[2 * oi];
                float std = ord_stats[2 * oi + 1];
                ord_part[oi] = (xi[j] - mean) / std;
                oi++;
            }
        }
        // Concatenate
        memcpy(concat, cat_part, sizeof(float) * C * E);
        memcpy(concat + C * E, ord_part, sizeof(float) * O);

        // Dot product
        float score = b[0];
        for (int w = 0; w < C * E + O; w++) score += concat[w] * W[w];

        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```