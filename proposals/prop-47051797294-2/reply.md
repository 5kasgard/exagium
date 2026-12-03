```hypothesis
Family: label-fm (factorization machine, rank-8).  
Why: Adult has mixed ordinal/categorical features; FMs capture pairwise interactions with O(k·d) parameters and inference cost, often beating linear models on tabular data. Rank 8 keeps weights small (~240 KiB) and inference fast (≈14·256·17 float loads/item).  
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or Ir/item > 1000.
```

```python
"""label-fm: Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Encodes ordinal as z-scored continuous, categorical as one-hot (255=unseen→zero).
Trains FM with logistic loss, Adam (lr=3e-3, L2=1e-4), rank k tuned on last 20% of train.in.
Exports per-column-per-byte lookup tables: linear weight, V vector, V² vector."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2 = 3e-3, 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
CANDIDATE_K = [4, 8, 16]   # tuned on the card's tuning split
TUNE_EPOCHS = 10           # quick epochs for tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_encoding(X, types, train_idx):
    """Compute ordinal mean/std and categorical vocab on train_idx only."""
    n, d = X.shape
    enc = []
    for j, t in enumerate(types):
        col = X[train_idx, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = col.mean(), col.std() or 1.0
            enc.append(("ord", mu, sd))
        else:
            vals = np.unique(col)
            enc.append(("cat", vals))
    return enc


def encode_matrix(X, enc, d_orig):
    """Convert raw byte matrix (n, d_orig) to dense feature matrix (n, d_feat)."""
    n = X.shape[0]
    feat_cols = []
    for j in range(d_orig):
        t = enc[j][0]
        if t == "ord":
            _, mu, sd = enc[j]
            z = (X[:, j].astype(np.float32) - mu) / sd
            feat_cols.append(z[:, None])
        else:
            _, vals = enc[j]
            idx = np.searchsorted(vals, X[:, j])
            idx = np.clip(idx, 0, len(vals) - 1)
            match = (vals[idx] == X[:, j])
            onehot = np.zeros((n, len(vals)), np.float32)
            onehot[match, idx[match]] = 1.0
            feat_cols.append(onehot)
    return np.concatenate(feat_cols, axis=1) if feat_cols else np.zeros((n, 0), np.float32)


def fm_logits(X, w0, w, V):
    """X: (n, d), w: (d,), V: (d, k) → logits (n,)"""
    linear = X @ w + w0
    XV = X @ V                      # (n, k)
    XV_sq = (X * X) @ (V * V)       # (n, k)
    inter = 0.5 * np.sum(XV * XV - XV_sq, axis=1)
    return linear + inter


def train_fm(X, y, w0, w, V, epochs, rng):
    n, d = X.shape
    k = V.shape[1]
    params = [w0, w, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits = fm_logits(xb, w0, w, V)
            p = 1.0 / (1.0 + np.exp(-logits))
            grad_logit = (p - yb).astype(np.float32)          # (batch,)

            # gradients
            gw0 = grad_logit.sum()
            gw = xb.T @ grad_logit + L2 * w
            XV = xb @ V                                       # (batch, k)
            gV = xb.T @ (grad_logit[:, None] * XV) - (xb * xb).T @ (grad_logit[:, None] * V) + L2 * V

            grads = [np.array([gw0], np.float32), gw, gV]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return w0, w, V


def evaluate_acc(X, y, w0, w, V):
    logits = fm_logits(X, w0, w, V)
    pred = (logits > 0).astype(np.int64)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d_orig = card["input"]["bytes"]
    types = card["input"]["types"]
    n = X_raw.shape[0]

    # --- tuning split (last 20% in file order) ---
    split = int(0.8 * n)
    train_idx = np.arange(split)
    tune_idx = np.arange(split, n)

    best_k, best_acc = 8, -1.0
    rng = np.random.default_rng(SEED)

    for k in CANDIDATE_K:
        enc = build_encoding(X_raw, types, train_idx)
        X_tr = encode_matrix(X_raw[train_idx], enc, d_orig)
        X_te = encode_matrix(X_raw[tune_idx], enc, d_orig)
        d_feat = X_tr.shape[1]

        w0 = np.array([0.0], np.float32)
        w = np.zeros(d_feat, np.float32)
        V = (rng.uniform(-1, 1, (d_feat, k)) * math.sqrt(6.0 / d_feat)).astype(np.float32)

        w0, w, V = train_fm(X_tr, y[train_idx], w0, w, V, TUNE_EPOCHS, rng)
        acc = evaluate_acc(X_te, y[tune_idx], w0, w, V)
        if acc > best_acc:
            best_acc, best_k = acc, k

    # --- final training on all data with best_k ---
    enc = build_encoding(X_raw, types, np.arange(n))
    X_all = encode_matrix(X_raw, enc, d_orig)
    d_feat = X_all.shape[1]

    w0 = np.array([0.0], np.float32)
    w = np.zeros(d_feat, np.float32)
    V = (rng.uniform(-1, 1, (d_feat, best_k)) * math.sqrt(6.0 / d_feat)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    w0, w, V = train_fm(X_all, y, w0, w, V, epochs, rng)

    # --- build per-column-per-byte lookup tables ---
    # For each original column j and byte value v (0..255), compute:
    #   linear_weight = sum_{feat in col j, value v} w[feat] * multiplier
    #   V_vec[f]      = sum_{feat} V[feat, f] * multiplier
    #   V_sq_vec[f]   = sum_{feat} (V[feat, f] * multiplier)^2
    # multiplier = z-score for ordinal, 1.0 for categorical in vocab, 0.0 otherwise.
    T_lin = np.zeros((d_orig, 256), np.float32)
    T_V   = np.zeros((d_orig, 256, best_k), np.float32)
    T_Vsq = np.zeros((d_orig, 256, best_k), np.float32)

    # map from (j, v) to feature indices and multipliers
    feat_of_col = []
    for j in range(d_orig):
        t = enc[j][0]
        if t == "ord":
            _, mu, sd = enc[j]
            # one feature for this column
            feat_idx = len(feat_of_col)
            feat_of_col.append({v: (feat_idx, (v - mu) / sd) for v in range(256)})
        else:
            _, vals = enc[j]
            mapping = {}
            for v in range(256):
                if v in vals:
                    idx = np.where(vals == v)[0][0]
                    # need global feature index: we'll compute after knowing all previous columns
                    mapping[v] = (None, 1.0)   # placeholder
                else:
                    mapping[v] = (None, 0.0)
            feat_of_col.append(mapping)

    # Now assign global feature indices
    global_idx = 0
    for j in range(d_orig):
        t = enc[j][0]
        if t == "ord":
            for v in range(256):
                feat_of_col[j][v] = (global_idx, feat_of_col[j][v][1])
            global_idx += 1
        else:
            _, vals = enc[j]
            for v in range(256):
                if v in vals:
                    feat_of_col[j][v] = (global_idx, 1.0)
                    global_idx += 1
                else:
                    feat_of_col[j][v] = (-1, 0.0)

    # Fill tables
    for j in range(d_orig):
        for v in range(256):
            idx, mult = feat_of_col[j][v]
            if idx >= 0:
                T_lin[j, v] = w[idx] * mult
                T_V[j, v] = V[idx] * mult
                T_Vsq[j, v] = (V[idx] * mult) ** 2

    # --- write weights.bin ---
    # Header: magic, d_orig, k, C, w0
    # Then for each j in 0..d_orig-1, each v in 0..255:
    #   float32 linear, float32 V[k], float32 Vsq[k]
    magic = 0x464D5F31  # "FM_1"
    C = card["classes"]
    header = struct.pack("<5i", magic, d_orig, best_k, C, 0)  # w0 after header? We'll pack separately.
    out = bytearray()
    out += struct.pack("<5i", magic, d_orig, best_k, C, 0)  # placeholder for w0
    out += w0.astype("<f4").tobytes()
    out += T_lin.astype("<f4").tobytes()
    out += T_V.astype("<f4").tobytes()
    out += T_Vsq.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d_orig bytes (one per original column).
 * Output record: one byte class index (0 or 1).
 * Weights format (little-endian):
 *   uint32 magic (0x464D5F31), d_orig, k, C, _pad
 *   float32 w0
 *   float32 T_lin[d_orig][256]
 *   float32 T_V[d_orig][256][k]
 *   float32 T_Vsq[d_orig][256][k] */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x464D5F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d_orig = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || k < 1 || k > 64 || d_orig < 1 || d_orig > 256) { fprintf(stderr, "bad header\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    float w0 = *p++;
    size_t table_lin_bytes = (size_t)d_orig * 256 * sizeof(float);
    size_t table_V_bytes   = (size_t)d_orig * 256 * k * sizeof(float);
    size_t table_Vsq_bytes = table_V_bytes;
    size_t expected = 20 + sizeof(float) + table_lin_bytes + table_V_bytes + table_Vsq_bytes;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *T_lin = p; p += d_orig * 256;
    const float *T_V   = p; p += d_orig * 256 * k;
    const float *T_Vsq = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = calloc(k, sizeof(float));
    float *sum_Vsq = calloc(k, sizeof(float));
    if (!sum_V || !sum_Vsq) { fprintf(stderr, "oom\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d_orig) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d_orig); return 3; }

        float lin = w0;
        memset(sum_V, 0, k * sizeof(float));
        memset(sum_Vsq, 0, k * sizeof(float));

        for (int j = 0; j < d_orig; j++) {
            unsigned char v = xi[j];
            const float *row_lin = T_lin + (size_t)j * 256;
            const float *row_V   = T_V   + (size_t)j * 256 * k;
            const float *row_Vsq = T_Vsq + (size_t)j * 256 * k;
            lin += row_lin[v];
            for (int f = 0; f < k; f++) {
                sum_V[f]   += row_V[v * k + f];
                sum_Vsq[f] += row_Vsq[v * k + f];
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < k; f++) {
            float sv = sum_V[f];
            inter += (sv * sv - sum_Vsq[f]) * 0.5f;
        }
        unsigned char pred = (lin + inter > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_V); free(sum_Vsq);
    return 0;
}
```