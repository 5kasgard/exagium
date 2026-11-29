```hypothesis
Family: label-emb-linear. Uses learned embeddings (dim=4) for categorical features and linear weights for ordinal features, followed by a linear output layer. This reduces parameters vs. one-hot linear model, captures category similarities, and should improve accuracy on Adult where categorical features have many levels. Inference is identical to label-linear (precomputed per-value logits), so cost per item is the same. If it does not beat label-linear on dev accuracy, the embeddings may not help or the chosen dimension is suboptimal.
```

```python
"""label-emb-linear: embeddings for categorical, linear for ordinal, then linear output.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports same format as label-linear (H=0): magic, d, H, C; T[d][256][C] as float32; b[C] as float32."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
EMB_DIM_CANDIDATES = [2, 4, 8]  # tuning split chooses best


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def split_indices(n, val_frac=0.2):
    val_size = int(n * val_frac)
    return np.arange(n - val_size), np.arange(n - val_size, n)


def build_cat_maps(X, cat_cols):
    """Return list of dicts: value -> embedding index (0..num_cats-1), unseen index = num_cats."""
    maps = []
    for j in cat_cols:
        vals = np.unique(X[:, j])
        mp = {v: i for i, v in enumerate(vals)}
        maps.append(mp)
    return maps


def build_lookup_tables(cat_maps, d, cat_cols):
    """For each feature j, an array of size 256 mapping byte value to embedding index (or unseen)."""
    lookup = []
    for j in range(d):
        if j in cat_cols:
            mp = cat_maps[cat_cols.index(j)]
            unseen = len(mp)
            arr = np.full(256, unseen, dtype=np.int32)
            for v, idx in mp.items():
                arr[v] = idx
            lookup.append(arr)
        else:
            lookup.append(None)
    return lookup


def train_model(X, y, ordinal_cols, cat_cols, cat_maps, lookup, E, epochs, batch_size, lr, l2, rng):
    n, d = X.shape
    C = 2
    num_ord = len(ordinal_cols)
    num_cat = len(cat_cols)

    # Ordinal stats
    mu = np.zeros(num_ord, np.float32)
    sd = np.ones(num_ord, np.float32)
    for i, j in enumerate(ordinal_cols):
        v = X[:, j].astype(np.float32)
        mu[i] = v.mean()
        sd[i] = v.std() or 1.0

    # Parameters
    # Ordinal: weight per class per ordinal feature -> shape (num_ord, C)
    W_ord = (rng.uniform(-1, 1, (num_ord, C)) * math.sqrt(6.0 / num_ord)).astype(np.float32)
    # Categorical: embeddings and output weights per cat feature
    emb = []
    W_cat = []
    for j in cat_cols:
        mp = cat_maps[cat_cols.index(j)]
        num_emb = len(mp) + 1  # +1 for unseen
        e = (rng.uniform(-1, 1, (num_emb, E)) * math.sqrt(6.0 / E)).astype(np.float32)
        w = (rng.uniform(-1, 1, (E, C)) * math.sqrt(6.0 / E)).astype(np.float32)
        emb.append(e)
        W_cat.append(w)
    bias = np.zeros(C, np.float32)

    params = [W_ord, bias] + emb + W_cat
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def compute_logits(X_batch):
        logits = np.tile(bias, (len(X_batch), 1))
        # ordinal
        for i, j in enumerate(ordinal_cols):
            z = (X_batch[:, j].astype(np.float32) - mu[i]) / sd[i]
            logits += z[:, None] * W_ord[i]
        # categorical
        for idx, j in enumerate(cat_cols):
            lut = lookup[j]
            emb_idx = lut[X_batch[:, j]]
            e = emb[idx][emb_idx]  # (batch, E)
            logits += e @ W_cat[idx]
        return logits

    def softmax_grad(logits, y_batch):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_batch)), y_batch] -= 1.0
        return probs / len(y_batch)

    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            Xb, yb = X[idx], y[idx]
            logits = compute_logits(Xb)
            g = softmax_grad(logits, yb).astype(np.float32)

            # Gradients
            grad_W_ord = np.zeros_like(W_ord)
            grad_bias = np.zeros_like(bias)
            grad_emb = [np.zeros_like(e) for e in emb]
            grad_W_cat = [np.zeros_like(w) for w in W_cat]

            # ordinal grads
            for i, j in enumerate(ordinal_cols):
                z = (Xb[:, j].astype(np.float32) - mu[i]) / sd[i]
                grad_W_ord[i] = (z[:, None] * g).sum(axis=0) + l2 * W_ord[i]
            grad_bias = g.sum(axis=0)

            # categorical grads
            for idx, j in enumerate(cat_cols):
                lut = lookup[j]
                emb_idx = lut[Xb[:, j]]
                e = emb[idx][emb_idx]  # (batch, E)
                # grad for W_cat
                grad_W_cat[idx] = e.T @ g + l2 * W_cat[idx]
                # grad for embeddings (scatter add)
                ge = g @ W_cat[idx].T  # (batch, E)
                np.add.at(grad_emb[idx], emb_idx, ge)

            grads = [grad_W_ord, grad_bias] + grad_emb + grad_W_cat
            t += 1
            for p, gr, (m, v) in zip(params, grads, state):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    return W_ord, bias, emb, W_cat, mu, sd


def evaluate(X, y, ordinal_cols, cat_cols, lookup, W_ord, bias, emb, W_cat, mu, sd):
    logits = np.tile(bias, (len(X), 1))
    for i, j in enumerate(ordinal_cols):
        z = (X[:, j].astype(np.float32) - mu[i]) / sd[i]
        logits += z[:, None] * W_ord[i]
    for idx, j in enumerate(cat_cols):
        lut = lookup[j]
        emb_idx = lut[X[:, j]]
        e = emb[idx][emb_idx]
        logits += e @ W_cat[idx]
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    types = card["input"]["types"]

    ordinal_cols = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_cols = [j for j, t in enumerate(types) if t == "categorical"]

    # Split for tuning (last 20% in file order)
    train_idx, val_idx = split_indices(len(X))
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    best_E = EMB_DIM_CANDIDATES[0]
    best_acc = -1.0

    for E in EMB_DIM_CANDIDATES:
        rng = np.random.default_rng(SEED)
        cat_maps = build_cat_maps(X_train, cat_cols)
        lookup = build_lookup_tables(cat_maps, d, cat_cols)

        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_train)))
        W_ord, bias, emb, W_cat, mu, sd = train_model(
            X_train, y_train, ordinal_cols, cat_cols, cat_maps, lookup,
            E, epochs, BATCH, LR, L2, rng
        )
        acc = evaluate(X_val, y_val, ordinal_cols, cat_cols, lookup,
                       W_ord, bias, emb, W_cat, mu, sd)
        if acc > best_acc:
            best_acc = acc
            best_E = E

    # Retrain on full data with best_E
    rng = np.random.default_rng(SEED)
    cat_maps = build_cat_maps(X, cat_cols)
    lookup = build_lookup_tables(cat_maps, d, cat_cols)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X)))
    W_ord, bias, emb, W_cat, mu, sd = train_model(
        X, y, ordinal_cols, cat_cols, cat_maps, lookup,
        best_E, epochs, BATCH, LR, L2, rng
    )

    # Build final lookup tables for all 256 values per feature using full cat_maps
    final_lookup = build_lookup_tables(cat_maps, d, cat_cols)

    # Compute effective T[d][256][C]
    T = np.zeros((d, 256, C), dtype=np.float32)
    for j in range(d):
        if j in ordinal_cols:
            i = ordinal_cols.index(j)
            for v in range(256):
                z = (v - mu[i]) / sd[i]
                T[j, v] = z * W_ord[i]
        else:
            idx = cat_cols.index(j)
            lut = final_lookup[j]
            for v in range(256):
                e = emb[idx][lut[v]]
                T[j, v] = e @ W_cat[idx]

    # Write weights.bin (same format as label-linear with H=0)
    out = struct.pack("<4i", 0x54424C31, d, 0, C)
    out += T.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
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