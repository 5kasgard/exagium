```hypothesis
Family: label-emb-linear. Learns a small embedding (E=2..8) per categorical column, z-scores ordinal columns, then fits a linear classifier on the concatenated vector. Embeddings capture category similarities, reducing dimensionality vs. one-hot and potentially improving accuracy over label-linear with similar or lower inference cost (only a few extra floats per category). Failure: dev accuracy ≤ 0.8524 (label-linear) or inference ns/item ≥ label-linear (60.3 ns).
```
```python
"""label-emb-linear: embedding + linear for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Tunes embedding dimension E on last 20% of train.in, then trains on all data."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS_TUNE = 10
EPOCHS_FULL = 30
E_CANDIDATES = [2, 4, 8]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]
    n = X_bytes.shape[0]

    # Identify categorical and ordinal columns
    cat_cols = [j for j, t in enumerate(types) if t == "categorical"]
    ord_cols = [j for j, t in enumerate(types) if t == "ordinal"]
    num_cat = len(cat_cols)
    num_ord = len(ord_cols)

    # Ordinal normalization stats (on full train for final, but for tuning we use train split)
    ord_mean = X_bytes[:, ord_cols].mean(axis=0).astype(np.float32)
    ord_std = X_bytes[:, ord_cols].std(axis=0).astype(np.float32)
    ord_std[ord_std == 0] = 1.0

    # Split for tuning: last 20% validation
    val_size = int(0.2 * n)
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    best_E = E_CANDIDATES[0]
    best_val_acc = -1.0

    for E in E_CANDIDATES:
        rng = np.random.default_rng(SEED + E * 1000)
        # Embeddings: for each cat column, 256 x E
        emb = [rng.uniform(-0.1, 0.1, (256, E)).astype(np.float32) for _ in range(num_cat)]
        # Linear weights: (num_cat*E + num_ord) x C
        W = rng.uniform(-0.1, 0.1, (num_cat * E + num_ord, C)).astype(np.float32)
        b = np.zeros(C, dtype=np.float32)

        # Adam state
        params = emb + [W, b]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0

        def forward_batch(X_batch):
            # X_batch: (bs, d) uint8
            bs = X_batch.shape[0]
            feats = np.zeros((bs, num_cat * E + num_ord), dtype=np.float32)
            off = 0
            for ci, col in enumerate(cat_cols):
                feats[:, off:off+E] = emb[ci][X_batch[:, col]]
                off += E
            for oi, col in enumerate(ord_cols):
                feats[:, off] = (X_batch[:, col].astype(np.float32) - ord_mean[oi]) / ord_std[oi]
                off += 1
            logits = feats @ W + b
            return logits, feats

        def loss_grad(logits, y_batch):
            # cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(len(y_batch)), y_batch] -= 1.0
            grad_logits = probs / len(y_batch)
            return grad_logits.astype(np.float32)

        # Train on train_idx
        X_train = X_bytes[train_idx]
        y_train = y[train_idx]
        n_train = len(train_idx)

        for _ in range(EPOCHS_TUNE):
            order = rng.permutation(n_train)
            for s in range(0, n_train, BATCH):
                idx = order[s:s+BATCH]
                Xb = X_train[idx]
                yb = y_train[idx]
                logits, feats = forward_batch(Xb)
                g_logits = loss_grad(logits, yb)
                # Gradients
                g_W = feats.T @ g_logits + L2 * W
                g_b = g_logits.sum(axis=0)
                g_emb = [np.zeros_like(e) for e in emb]
                # backprop to embeddings
                g_feats = g_logits @ W.T  # (bs, total_feat)
                off = 0
                for ci in range(num_cat):
                    g_emb[ci][Xb[:, cat_cols[ci]]] += g_feats[:, off:off+E]
                    off += E
                off += num_ord  # ordinal gradients not needed for embeddings
                grads = g_emb + [g_W, g_b]
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m[i] = 0.9 * m[i] + 0.1 * gr
                    v[i] = 0.999 * v[i] + 0.001 * gr * gr
                    m_hat = m[i] / (1 - 0.9 ** t)
                    v_hat = v[i] / (1 - 0.999 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Evaluate on validation
        X_val = X_bytes[val_idx]
        y_val = y[val_idx]
        logits_val, _ = forward_batch(X_val)
        pred = logits_val.argmax(axis=1)
        acc = (pred == y_val).mean()
        if acc > best_val_acc:
            best_val_acc = acc
            best_E = E

    # Retrain on full data with best_E
    E = best_E
    rng = np.random.default_rng(SEED + E * 1000 + 1)
    emb = [rng.uniform(-0.1, 0.1, (256, E)).astype(np.float32) for _ in range(num_cat)]
    W = rng.uniform(-0.1, 0.1, (num_cat * E + num_ord, C)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = emb + [W, b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    X_train = X_bytes
    y_train = y
    n_train = n

    for _ in range(EPOCHS_FULL):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s+BATCH]
            Xb = X_train[idx]
            yb = y_train[idx]
            logits, feats = forward_batch(Xb)
            g_logits = loss_grad(logits, yb)
            g_W = feats.T @ g_logits + L2 * W
            g_b = g_logits.sum(axis=0)
            g_emb = [np.zeros_like(e) for e in emb]
            g_feats = g_logits @ W.T
            off = 0
            for ci in range(num_cat):
                g_emb[ci][Xb[:, cat_cols[ci]]] += g_feats[:, off:off+E]
                off += E
            off += num_ord
            grads = g_emb + [g_W, g_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    # Header: magic, version, d, num_cat, num_ord, E, C, types[14] (0=ord,1=cat)
    magic = 0x454D424C  # 'EMBL'
    version = 1
    types_arr = bytearray(1 if t == "categorical" else 0 for t in types)
    header = struct.pack("<7I", magic, version, d, num_cat, num_ord, E, C) + bytes(types_arr)
    # Embeddings
    emb_bytes = b"".join(e.astype("<f4").tobytes() for e in emb)
    # Ordinal stats
    ord_bytes = b"".join(struct.pack("<2f", ord_mean[i], ord_std[i]) for i in range(num_ord))
    # Linear weights and bias
    W_bytes = W.astype("<f4").tobytes()
    b_bytes = b.astype("<f4").tobytes()
    out = header + emb_bytes + ord_bytes + W_bytes + b_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-emb-linear inference: ./infer weights.bin in.rec N */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Parse header
    if (nw < 28) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hdr = (uint32_t *)w;
    if (hdr[0] != 0x454D424C) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t version = hdr[1];
    uint32_t d = hdr[2];
    uint32_t num_cat = hdr[3];
    uint32_t num_ord = hdr[4];
    uint32_t E = hdr[5];
    uint32_t C = hdr[6];
    if (C != 2 || d != 14) { fprintf(stderr, "unexpected dims\n"); return 3; }
    unsigned char *types = w + 28;
    // Pointers after header + types (14 bytes)
    unsigned char *ptr = w + 28 + 14;
    // Align to 4 bytes? Not needed, we use float*.
    float *emb = (float *)ptr;
    ptr += num_cat * 256 * E * sizeof(float);
    float *ord_stats = (float *)ptr; // [mean0, std0, mean1, std1, ...]
    ptr += num_ord * 2 * sizeof(float);
    float *W = (float *)ptr;
    ptr += (num_cat * E + num_ord) * C * sizeof(float);
    float *b = (float *)ptr;
    // Validate total size
    if (ptr + C * sizeof(float) - w != nw) {
        fprintf(stderr, "bad weights size: expected %ld got %ld\n", ptr + C*sizeof(float) - w, nw);
        return 3;
    }

    // Precompute column indices for cat and ord
    int cat_cols[14], ord_cols[14];
    int nc = 0, no = 0;
    for (int j = 0; j < d; j++) {
        if (types[j]) cat_cols[nc++] = j;
        else ord_cols[no++] = j;
    }

    float *feat = malloc((num_cat * E + num_ord) * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Build feature vector
        int foff = 0;
        for (int ci = 0; ci < num_cat; ci++) {
            int col = cat_cols[ci];
            const float *e = emb + (ci * 256 + xi[col]) * E;
            for (int eidx = 0; eidx < E; eidx++) feat[foff++] = e[eidx];
        }
        for (int oi = 0; oi < num_ord; oi++) {
            int col = ord_cols[oi];
            float mean = ord_stats[2*oi];
            float std = ord_stats[2*oi+1];
            feat[foff++] = (xi[col] - mean) / std;
        }

        // Linear layer
        for (int c = 0; c < C; c++) logits[c] = b[c];
        for (int f = 0; f < foff; f++) {
            float fv = feat[f];
            for (int c = 0; c < C; c++) logits[c] += fv * W[f * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```