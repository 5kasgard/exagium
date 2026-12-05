```hypothesis
Family: label-fm (Factorization Machine with per-class embeddings).
Why: Adult has mixed ordinal/categorical features; FM captures pairwise interactions cheaply (O(d*k*C) per item) while staying linear in the number of features. With k=4 it adds only ~36K parameters vs label-linear's ~7K, but interactions should boost accuracy above 0.8524. Inference remains fast: a few hundred FLOPs/item.
Failure signal: If dev accuracy ≤ 0.8524 or Ir/item > 1500 (2× label-linear), the family does not justify its complexity.
```

```python
"""Factorization Machine for tabular label tasks (binary).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes ordinal as z-scored (training quantiles), categorical as raw byte index.
Learns per-feature linear weights and per-feature per-class embeddings (dim k).
Exports lookup tables for all 256 byte values per feature: linear[d][256][C], emb[d][256][k][C], bias[C].
Magic 0x464D4C31 ('FML1')."""
import json, math, struct, sys

import numpy as np

SEED = 1
K_CHOICES = [2, 4, 8]
LR_CHOICES = [1e-3, 3e-3, 1e-2]
L2_CHOICES = [1e-4, 1e-3]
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


def split_train_val(X, y, val_frac=0.2):
    n = X.shape[0]
    val_n = int(n * val_frac)
    return X[:-val_n], y[:-val_n], X[-val_n:], y[-val_n:]


def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    types = card["input"]["types"]

    # Split for tuning (last 20% in file order)
    X_tr, y_tr, X_val, y_val = split_train_val(X_bytes, y, 0.2)

    # Precompute ordinal stats on training split
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    mu = np.zeros(d, np.float64)
    sd = np.ones(d, np.float64)
    for j in ord_idx:
        v = X_tr[:, j].astype(np.float64)
        mu[j], sd[j] = v.mean(), v.std() or 1.0

    def zscore(X, j):
        return (X[:, j].astype(np.float32) - mu[j]) / sd[j]

    best_acc = -1.0
    best_cfg = None
    best_params = None

    rng = np.random.default_rng(SEED)

    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                # Initialize parameters
                # Linear: for ordinal we keep per-feature vector (d_ord, C); for categorical full table (d, 256, C)
                w_ord = (rng.uniform(-1, 1, (len(ord_idx), C)) * math.sqrt(6.0 / C)).astype(np.float32)
                w_cat = np.zeros((d, 256, C), np.float32)
                # Embeddings: ord (d_ord, k, C), cat (d, 256, k, C)
                v_ord = (rng.uniform(-1, 1, (len(ord_idx), k, C)) * math.sqrt(6.0 / (k * C))).astype(np.float32)
                v_cat = np.zeros((d, 256, k, C), np.float32)
                bias = np.zeros(C, np.float32)

                # Adam state
                params = [w_ord, w_cat, v_ord, v_cat, bias]
                state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
                t = 0

                n_tr = X_tr.shape[0]
                epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
                for _ in range(epochs):
                    order = rng.permutation(n_tr)
                    for s in range(0, n_tr, BATCH):
                        idx = order[s:s + BATCH]
                        Xb = X_tr[idx]
                        yb = y_tr[idx]
                        B = len(yb)

                        # Forward
                        logits = np.tile(bias, (B, 1))
                        # Linear part
                        for oi, j in enumerate(ord_idx):
                            z = zscore(Xb, j)[:, None]  # (B,1)
                            logits += z @ w_ord[oi:oi+1]  # (B,C)
                        for j in cat_idx:
                            vals = Xb[:, j]
                            logits += w_cat[j][vals]
                        # Interaction part
                        for c in range(C):
                            sum_emb = np.zeros(B, np.float32)
                            sum_sq = np.zeros(B, np.float32)
                            for oi, j in enumerate(ord_idx):
                                z = zscore(Xb, j)  # (B,)
                                v = v_ord[oi, :, c]  # (k,)
                                emb = z[:, None] * v[None, :]  # (B,k)
                                sum_emb += emb.sum(axis=1)
                                sum_sq += (emb * emb).sum(axis=1)
                            for j in cat_idx:
                                vals = Xb[:, j]
                                v = v_cat[j, vals, :, c]  # (B,k)
                                sum_emb += v.sum(axis=1)
                                sum_sq += (v * v).sum(axis=1)
                            inter = 0.5 * (sum_emb * sum_emb - sum_sq)
                            logits[:, c] += inter

                        # Softmax + cross-entropy gradient
                        logits -= logits.max(axis=1, keepdims=True)
                        exp_logits = np.exp(logits)
                        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
                        probs[np.arange(B), yb] -= 1.0
                        grad_logits = probs / B  # (B,C)

                        # Gradients
                        gw_ord = np.zeros_like(w_ord)
                        gw_cat = np.zeros_like(w_cat)
                        gv_ord = np.zeros_like(v_ord)
                        gv_cat = np.zeros_like(v_cat)
                        gbias = grad_logits.sum(axis=0)

                        # Linear grads
                        for oi, j in enumerate(ord_idx):
                            z = zscore(Xb, j)[:, None]  # (B,1)
                            gw_ord[oi] += (z.T @ grad_logits).ravel()
                        for j in cat_idx:
                            vals = Xb[:, j]
                            for c in range(C):
                                np.add.at(gw_cat[j, :, c], vals, grad_logits[:, c])

                        # Interaction grads
                        for c in range(C):
                            # dL/d(inter) = grad_logits[:, c]
                            g_inter = grad_logits[:, c]  # (B,)
                            # For each feature, d(inter)/d(emb) = g_inter * (sum_emb - emb)
                            # where emb is the per-sample per-factor embedding
                            for oi, j in enumerate(ord_idx):
                                z = zscore(Xb, j)  # (B,)
                                v = v_ord[oi, :, c]  # (k,)
                                emb = z[:, None] * v[None, :]  # (B,k)
                                sum_emb = emb.sum(axis=1)  # (B,)
                                # d(inter)/d(emb_{b,f}) = g_inter[b] * (sum_emb[b] - emb[b,f])
                                g_emb = g_inter[:, None] * (sum_emb[:, None] - emb)  # (B,k)
                                # d(emb)/d(v_f) = z_b
                                gv_ord[oi, :, c] += (z[:, None] * g_emb).sum(axis=0)
                                # d(emb)/d(z_b) = v_f
                                # but z depends on x; we don't backprop to input
                            for j in cat_idx:
                                vals = Xb[:, j]
                                v = v_cat[j, vals, :, c]  # (B,k)
                                sum_emb = v.sum(axis=1)
                                g_emb = g_inter[:, None] * (sum_emb[:, None] - v)  # (B,k)
                                for f in range(k):
                                    np.add.at(gv_cat[j, :, f, c], vals, g_emb[:, f])

                        # L2 regularization
                        gw_ord += l2 * w_ord
                        gw_cat += l2 * w_cat
                        gv_ord += l2 * v_ord
                        gv_cat += l2 * v_cat

                        grads = [gw_ord, gw_cat, gv_ord, gv_cat, gbias]
                        t += 1
                        for i, (p, gr) in enumerate(zip(params, grads)):
                            m, v = state[i]
                            m *= 0.9; m += 0.1 * gr
                            v *= 0.999; v += 0.001 * gr * gr
                            m_hat = m / (1 - 0.9 ** t)
                            v_hat = v / (1 - 0.999 ** t)
                            p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

                # Validation accuracy
                # Build full lookup tables for validation
                linear_table = np.zeros((d, 256, C), np.float32)
                emb_table = np.zeros((d, 256, k, C), np.float32)
                for oi, j in enumerate(ord_idx):
                    for val in range(256):
                        z = (val - mu[j]) / sd[j]
                        linear_table[j, val] = z * w_ord[oi]
                        emb_table[j, val] = z * v_ord[oi]
                for j in cat_idx:
                    linear_table[j] = w_cat[j]
                    emb_table[j] = v_cat[j]

                # Validate
                val_logits = np.tile(bias, (X_val.shape[0], 1))
                for c in range(C):
                    sum_emb = np.zeros(X_val.shape[0], np.float32)
                    sum_sq = np.zeros(X_val.shape[0], np.float32)
                    for j in range(d):
                        vals = X_val[:, j]
                        val_logits[:, c] += linear_table[j, vals, c]
                        v = emb_table[j, vals, :, c]
                        sum_emb += v.sum(axis=1)
                        sum_sq += (v * v).sum(axis=1)
                    val_logits[:, c] += 0.5 * (sum_emb * sum_emb - sum_sq)
                val_acc = accuracy(val_logits, y_val)

                if val_acc > best_acc:
                    best_acc = val_acc
                    best_cfg = (k, lr, l2)
                    best_params = (linear_table.copy(), emb_table.copy(), bias.copy())
                    print(f"Tuning: k={k} lr={lr} l2={l2} val_acc={val_acc:.4f}", file=sys.stderr)

    # Retrain on full train with best config
    k, lr, l2 = best_cfg
    linear_table, emb_table, bias = best_params
    # We'll just continue training from best_params on full data (optional, but contract says train on all of train)
    # For simplicity, we do a few more epochs on full data.
    X_full, y_full = X_bytes, y
    n_full = X_full.shape[0]
    # Convert tables back to parameter form for ordinal? Instead, we can fine-tune the tables directly.
    # But ordinal tables are constrained; we'll keep the parametric form for fine-tuning.
    # Extract ordinal params from tables (using first observed value?).
    # Simpler: retrain from scratch on full data with best_cfg (fast enough).
    print(f"Retraining on full data with k={k} lr={lr} l2={l2}", file=sys.stderr)
    rng = np.random.default_rng(SEED)
    w_ord = (rng.uniform(-1, 1, (len(ord_idx), C)) * math.sqrt(6.0 / C)).astype(np.float32)
    w_cat = np.zeros((d, 256, C), np.float32)
    v_ord = (rng.uniform(-1, 1, (len(ord_idx), k, C)) * math.sqrt(6.0 / (k * C))).astype(np.float32)
    v_cat = np.zeros((d, 256, k, C), np.float32)
    bias = np.zeros(C, np.float32)
    params = [w_ord, w_cat, v_ord, v_cat, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_full))
    for _ in range(epochs):
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s + BATCH]
            Xb = X_full[idx]
            yb = y_full[idx]
            B = len(yb)

            logits = np.tile(bias, (B, 1))
            for oi, j in enumerate(ord_idx):
                z = zscore(Xb, j)[:, None]
                logits += z @ w_ord[oi:oi+1]
            for j in cat_idx:
                vals = Xb[:, j]
                logits += w_cat[j][vals]
            for c in range(C):
                sum_emb = np.zeros(B, np.float32)
                sum_sq = np.zeros(B, np.float32)
                for oi, j in enumerate(ord_idx):
                    z = zscore(Xb, j)
                    v = v_ord[oi, :, c]
                    emb = z[:, None] * v[None, :]
                    sum_emb += emb.sum(axis=1)
                    sum_sq += (emb * emb).sum(axis=1)
                for j in cat_idx:
                    vals = Xb[:, j]
                    v = v_cat[j, vals, :, c]
                    sum_emb += v.sum(axis=1)
                    sum_sq += (v * v).sum(axis=1)
                inter = 0.5 * (sum_emb * sum_emb - sum_sq)
                logits[:, c] += inter

            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B

            gw_ord = np.zeros_like(w_ord)
            gw_cat = np.zeros_like(w_cat)
            gv_ord = np.zeros_like(v_ord)
            gv_cat = np.zeros_like(v_cat)
            gbias = grad_logits.sum(axis=0)

            for oi, j in enumerate(ord_idx):
                z = zscore(Xb, j)[:, None]
                gw_ord[oi] += (z.T @ grad_logits).ravel()
            for j in cat_idx:
                vals = Xb[:, j]
                for c in range(C):
                    np.add.at(gw_cat[j, :, c], vals, grad_logits[:, c])

            for c in range(C):
                g_inter = grad_logits[:, c]
                for oi, j in enumerate(ord_idx):
                    z = zscore(Xb, j)
                    v = v_ord[oi, :, c]
                    emb = z[:, None] * v[None, :]
                    sum_emb = emb.sum(axis=1)
                    g_emb = g_inter[:, None] * (sum_emb[:, None] - emb)
                    gv_ord[oi, :, c] += (z[:, None] * g_emb).sum(axis=0)
                for j in cat_idx:
                    vals = Xb[:, j]
                    v = v_cat[j, vals, :, c]
                    sum_emb = v.sum(axis=1)
                    g_emb = g_inter[:, None] * (sum_emb[:, None] - v)
                    for f in range(k):
                        np.add.at(gv_cat[j, :, f, c], vals, g_emb[:, f])

            gw_ord += l2 * w_ord
            gw_cat += l2 * w_cat
            gv_ord += l2 * v_ord
            gv_cat += l2 * v_cat

            grads = [gw_ord, gw_cat, gv_ord, gv_cat, gbias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Build final tables
    linear_table = np.zeros((d, 256, C), np.float32)
    emb_table = np.zeros((d, 256, k, C), np.float32)
    for oi, j in enumerate(ord_idx):
        for val in range(256):
            z = (val - mu[j]) / sd[j]
            linear_table[j, val] = z * w_ord[oi]
            emb_table[j, val] = z * v_ord[oi]
    for j in cat_idx:
        linear_table[j] = w_cat[j]
        emb_table[j] = v_cat[j]

    # Write weights.bin
    magic = 0x464D4C31  # 'FML1'
    out = struct.pack("<4i", magic, d, k, C)
    out += linear_table.astype("<f4").tobytes()
    out += emb_table.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks.
 * ./infer weights.bin in.rec N
 * Weights format: magic 0x464D4C31, int32 d, k, C;
 * float32 linear[d][256][C], emb[d][256][k][C], bias[C].
 * Input record: d bytes. Output: one byte class index (argmax). */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || k < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * k * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *emb = linear + (long)d * 256 * C;
    const float *bias = emb + (long)d * 256 * k * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(sizeof(float) * C);
    float *sum_emb = malloc(sizeof(float) * C);
    float *sum_sq = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        for (int c = 0; c < C; c++) {
            logits[c] = bias[c];
            sum_emb[c] = 0.0f;
            sum_sq[c] = 0.0f;
        }
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin_row = linear + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) logits[c] += lin_row[c];
            const float *emb_row = emb + ((long)j * 256 + v) * k * C;
            for (int c = 0; c < C; c++) {
                for (int f = 0; f < k; f++) {
                    float e = emb_row[(long)f * C + c];
                    sum_emb[c] += e;
                    sum_sq[c] += e * e;
                }
            }
        }
        for (int c = 0; c < C; c++) logits[c] += 0.5f * (sum_emb[c] * sum_emb[c] - sum_sq[c]);
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```