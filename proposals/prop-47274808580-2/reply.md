```hypothesis
Family: label-emblinear (embedding + linear). Categorical columns get learned embeddings (size E) instead of one-hot, ordinal columns are z-scored. A single linear layer on the concatenated features. This reduces parameter count vs label-linear's one-hot tables, improves generalization on sparse categoricals, and keeps inference fast (lookup + small matvec). Hyperparameters E and L2 are chosen on the last 20% of train.in. Failure mode: if best dev accuracy ≤ label-linear's 0.8524 or inference cost exceeds label-linear.
```

```python
"""label-emblinear: embedding + linear for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes ordinal as z-scored scalars, categorical as learned embeddings (size E).
Linear layer on concatenated features. Adam lr=3e-3, minibatch 64, epochs=min(50, ceil(600000/n)).
Tunes E in {2,4,8,16} and L2 in {1e-4,1e-3,1e-2} on last 20% of train.in, then retrains on all.
Weights format (little-endian):
  magic(0x454D424C), d, E, C, H=0, n_ord, n_cat, types[d]
  per ordinal: mean, std, W_ord[C]
  per cat: emb[256*E], W_cat[E*C]
  bias[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 50
E_CANDIDATES = (2, 4, 8, 16)
L2_CANDIDATES = (1e-4, 1e-3, 1e-2)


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
    return X[:-val_size], y[:-val_size], X[-val_size:], y[-val_size:]


def accuracy(logits, y):
    return np.mean(np.argmax(logits, axis=1) == y)


def train_model(X_tr, y_tr, X_val, y_val, card, E, L2, epochs, rng):
    d = card["input"]["bytes"]
    C = card["classes"]
    types = card["input"]["types"]
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    n_ord, n_cat = len(ord_idx), len(cat_idx)

    # Statistics for ordinal on training split
    means = X_tr[:, ord_idx].mean(axis=0).astype(np.float64)
    stds = X_tr[:, ord_idx].std(axis=0).astype(np.float64)
    stds[stds == 0] = 1.0

    # Initialize parameters
    emb = (rng.uniform(-1, 1, (n_cat, 256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W_ord = (rng.uniform(-1, 1, (n_ord, C)) * math.sqrt(6.0 / 1)).astype(np.float32)
    W_cat = (rng.uniform(-1, 1, (n_cat, E, C)) * math.sqrt(6.0 / E)).astype(np.float32)
    bias = np.zeros(C, np.float32)

    params = [emb, W_ord, W_cat, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_tr.shape[0]
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_tr[idx]
            yb = y_tr[idx]
            bs = len(yb)

            # Forward
            logits = np.tile(bias, (bs, 1))
            # Ordinal
            for oi, j in enumerate(ord_idx):
                vals = (xb[:, j].astype(np.float32) - means[oi]) / stds[oi]
                logits += vals[:, None] * W_ord[oi]
            # Categorical
            for ci, j in enumerate(cat_idx):
                emb_batch = emb[ci, xb[:, j]]  # (bs, E)
                logits += emb_batch @ W_cat[ci]

            # Softmax + gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grad = (probs / bs).astype(np.float32)  # (bs, C)

            # Gradients
            dbias = grad.sum(axis=0)
            dW_ord = np.zeros_like(W_ord)
            dW_cat = np.zeros_like(W_cat)
            demb = np.zeros_like(emb)

            for oi, j in enumerate(ord_idx):
                vals = (xb[:, j].astype(np.float32) - means[oi]) / stds[oi]
                dW_ord[oi] = (vals[:, None] * grad).sum(axis=0) + L2 * W_ord[oi]

            for ci, j in enumerate(cat_idx):
                emb_batch = emb[ci, xb[:, j]]
                dW_cat[ci] = emb_batch.T @ grad + L2 * W_cat[ci]
                demb_batch = grad @ W_cat[ci].T  # (bs, E)
                # Scatter-add into demb
                for b in range(bs):
                    demb[ci, xb[b, j]] += demb_batch[b]

            grads = [demb, dW_ord, dW_cat, dbias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Validation accuracy
    val_logits = np.tile(bias, (X_val.shape[0], 1))
    for oi, j in enumerate(ord_idx):
        vals = (X_val[:, j].astype(np.float32) - means[oi]) / stds[oi]
        val_logits += vals[:, None] * W_ord[oi]
    for ci, j in enumerate(cat_idx):
        val_logits += emb[ci, X_val[:, j]] @ W_cat[ci]
    val_acc = accuracy(val_logits, y_val)

    return val_acc, (means, stds, emb, W_ord, W_cat, bias)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]
    d = card["input"]["bytes"]

    rng = np.random.default_rng(SEED)

    # Split for tuning (last 20% in file order)
    X_tr, y_tr, X_val, y_val = split_data(X, y, 0.2)
    epochs_tune = min(MAX_EPOCHS, math.ceil(SAMPLES / X_tr.shape[0]))

    best_acc = -1.0
    best_params = None
    best_E = E_CANDIDATES[0]
    best_L2 = L2_CANDIDATES[0]

    for E in E_CANDIDATES:
        for L2 in L2_CANDIDATES:
            acc, params = train_model(X_tr, y_tr, X_val, y_val, card, E, L2, epochs_tune, rng)
            if acc > best_acc:
                best_acc = acc
                best_E = E
                best_L2 = L2
                best_params = params

    # Retrain on full data with best hyperparameters
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / X.shape[0]))
    rng_full = np.random.default_rng(SEED)  # Reset seed for reproducibility
    _, final_params = train_model(X, y, X[:1], y[:1], card, best_E, best_L2, epochs_full, rng_full)
    means, stds, emb, W_ord, W_cat, bias = final_params

    # Write weights file
    n_ord = sum(1 for t in types if t == "ordinal")
    n_cat = sum(1 for t in types if t == "categorical")
    types_arr = np.array([0 if t == "ordinal" else 1 for t in types], dtype=np.int32)

    out = bytearray()
    out += struct.pack("<6i", 0x454D424C, d, best_E, C, 0, n_ord)  # magic, d, E, C, H=0, n_ord
    out += struct.pack("<i", n_cat)
    out += types_arr.tobytes()

    # Per column in order
    ord_ptr = 0
    cat_ptr = 0
    for t in types:
        if t == "ordinal":
            out += struct.pack("<2f", means[ord_ptr], stds[ord_ptr])
            out += W_ord[ord_ptr].astype("<f4").tobytes()
            ord_ptr += 1
        else:
            out += emb[cat_ptr].astype("<f4").tobytes()
            out += W_cat[cat_ptr].astype("<f4").tobytes()
            cat_ptr += 1

    out += bias.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emblinear inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: one byte class index (argmax). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 24 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3], H = hd[4], n_ord = hd[5], n_cat = hd[6];
    if (C < 1 || C > 256 || H != 0 || n_ord + n_cat != d) { fprintf(stderr, "bad header\n"); return 3; }

    int32_t *types = (int32_t *)(hd + 7);
    float *ptr = (float *)(types + d);

    // Allocate per-column pointers
    float **ord_mean = malloc(n_ord * sizeof(float *));
    float **ord_std = malloc(n_ord * sizeof(float *));
    float **ord_W = malloc(n_ord * sizeof(float *));
    float **cat_emb = malloc(n_cat * sizeof(float *));
    float **cat_W = malloc(n_cat * sizeof(float *));

    int oi = 0, ci = 0;
    for (int j = 0; j < d; j++) {
        if (types[j] == 0) { // ordinal
            ord_mean[oi] = ptr; ptr += 1;
            ord_std[oi] = ptr; ptr += 1;
            ord_W[oi] = ptr; ptr += C;
            oi++;
        } else { // categorical
            cat_emb[ci] = ptr; ptr += 256 * E;
            cat_W[ci] = ptr; ptr += E * C;
            ci++;
        }
    }
    float *bias = ptr;

    // Validate total size
    long expected = 24 + 4L * d + n_ord * (2 + C) * 4L + n_cat * (256L * E + E * C) * 4L + C * 4L;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize with bias
        for (int c = 0; c < C; c++) acc[c] = bias[c];

        oi = 0; ci = 0;
        for (int j = 0; j < d; j++) {
            if (types[j] == 0) { // ordinal
                float val = (xi[j] - ord_mean[oi][0]) / ord_std[oi][0];
                for (int c = 0; c < C; c++) acc[c] += val * ord_W[oi][c];
                oi++;
            } else { // categorical
                const float *emb = cat_emb[ci] + xi[j] * E;
                const float *W = cat_W[ci];
                for (int e = 0; e < E; e++) {
                    float ev = emb[e];
                    for (int c = 0; c < C; c++) acc[c] += ev * W[e * C + c];
                }
                ci++;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```