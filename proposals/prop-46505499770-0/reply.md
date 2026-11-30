```hypothesis
Family: label-fm (Factorization Machine with small embedding size).
Why: FM captures pairwise feature interactions with O(d*k) parameters, adding minimal compute over linear models. Adult has many categorical features where interactions (e.g., education×occupation) are known to help. With k=4 we expect >0.855 accuracy at ~1000 Ir/item (between label-linear and label-mlp16).
Failure: If dev accuracy ≤ 0.8524 or Ir/item > 1500, the model does not justify its complexity.
```

```python
"""Factorization Machine (degree 2) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes ordinal as z-score, categorical as one-hot (unseen=zero).
Trains FM with logistic loss, Adam, L2. Chooses embedding size k on tuning split (last 20%).
Exports per-column lookup tables: magic 0x464D5442, d_raw, k, w0,
then for each raw column: linear_table[256] (float32), embedding_table[256*k] (float32)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
EPOCHS = 50
K_CHOICES = [2, 4, 8]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def encode_columns(card, X_raw):
    """X_raw: (n, d_raw) uint8. Returns (X_enc, encodings, offsets).
    X_enc: (n, d_enc) float32. encodings[j] is (256, d_j) float32.
    offsets[j] gives start column in X_enc for raw column j."""
    n, d_raw = X_raw.shape
    encodings = []
    offsets = []
    cols = []
    for j, t in enumerate(card["input"]["types"]):
        v = X_raw[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd).astype(np.float32)[:, None]  # (256,1)
            d_j = 1
        else:
            vals = np.unique(X_raw[:, j])
            d_j = len(vals)
            E = np.zeros((256, d_j), np.float32)
            E[vals, np.arange(d_j)] = 1.0
        encodings.append(E)
        offsets.append(sum(e.shape[1] for e in encodings[:-1]) if encodings else 0)
        cols.append(E[X_raw[:, j]])
    X_enc = np.concatenate(cols, axis=1).astype(np.float32)
    return X_enc, encodings, offsets

def fm_score(X, w0, w, V):
    """X: (n, d), w: (d), V: (d, k) -> scores (n)"""
    linear = w0 + X @ w
    Vx = X @ V                    # (n, k)
    Vx_sq = (X * X) @ (V * V)     # (n, k)
    pairwise = 0.5 * np.sum(Vx * Vx - Vx_sq, axis=1)
    return linear + pairwise

def train_fm(X, y, k, rng):
    n, d = X.shape
    w0 = 0.0
    w = np.zeros(d, np.float32)
    V = (rng.uniform(-1, 1, (d, k)) * math.sqrt(6.0 / d)).astype(np.float32)
    params = [w0, w, V]
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # forward
            scores = fm_score(xb, w0, w, V)
            p = 1.0 / (1.0 + np.exp(-scores))
            grad = (p - yb).astype(np.float32)  # (b,)
            # gradients
            gw0 = grad.mean()
            gw = (xb.T @ grad) / len(idx) + L2 * w
            Vx = xb @ V
            gV = (xb.T @ (grad[:, None] * Vx)) / len(idx) - (xb.T @ (grad[:, None] * (xb @ (V * V)))) / len(idx) + L2 * V
            # Adam updates
            t += 1
            for param, grad_p, m, v in [
                (w0, gw0, m_w0, v_w0),
                (w, gw, m_w, v_w),
                (V, gV, m_V, v_V),
            ]:
                if np.isscalar(param):
                    m = beta1 * m + (1 - beta1) * grad_p
                    v = beta2 * v + (1 - beta2) * grad_p * grad_p
                    m_hat = m / (1 - beta1 ** t)
                    v_hat = v / (1 - beta2 ** t)
                    param -= LR * m_hat / (np.sqrt(v_hat) + eps)
                else:
                    m[:] = beta1 * m + (1 - beta1) * grad_p
                    v[:] = beta2 * v + (1 - beta2) * grad_p * grad_p
                    m_hat = m / (1 - beta1 ** t)
                    v_hat = v / (1 - beta2 ** t)
                    param -= LR * m_hat / (np.sqrt(v_hat) + eps)
    return w0, w, V

def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float32)
    n = X_raw.shape[0]
    tune_size = n // 5
    train_size = n - tune_size
    X_train_raw, X_tune_raw = X_raw[:train_size], X_raw[train_size:]
    y_train, y_tune = y[:train_size], y[train_size:]

    # Encode once on full training set statistics (as per card: choose settings on tuning split, then train on all)
    # But we need encoding stats from the whole train? The contract: "choose them on the card's tuning split only ... then train on all of train".
    # For deterministic encoding, we compute statistics (mean/std, categories) on the entire train.in (as label-linear does).
    X_enc_full, encodings, offsets = encode_columns(card, X_raw)
    X_train = X_enc_full[:train_size]
    X_tune = X_enc_full[train_size:]

    rng = np.random.default_rng(SEED)
    best_k, best_acc = None, -1.0
    for k in K_CHOICES:
        w0, w, V = train_fm(X_train, y_train, k, np.random.default_rng(SEED))
        scores = fm_score(X_tune, w0, w, V)
        preds = (scores > 0).astype(np.float32)
        acc = (preds == y_tune).mean()
        if acc > best_acc:
            best_acc, best_k = acc, k
            best_params = (w0, w, V)

    # Retrain on full data with best_k
    w0, w, V = train_fm(X_enc_full, y, best_k, np.random.default_rng(SEED))

    # Build per-column lookup tables
    d_raw = card["input"]["bytes"]
    linear_tables = np.zeros((d_raw, 256), np.float32)
    emb_tables = np.zeros((d_raw, 256, best_k), np.float32)
    for j in range(d_raw):
        E = encodings[j]                 # (256, d_j)
        off = offsets[j]
        d_j = E.shape[1]
        w_j = w[off:off + d_j]
        V_j = V[off:off + d_j]
        linear_tables[j] = E @ w_j
        emb_tables[j] = E @ V_j

    # Write weights.bin
    magic = 0x464D5442  # FMTB
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<4i", magic, d_raw, best_k, 2))
        f.write(struct.pack("<f", w0))
        for j in range(d_raw):
            f.write(linear_tables[j].astype("<f4").tobytes())
            f.write(emb_tables[j].astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks.
 * ./infer weights.bin in.rec N
 * Input record: d_raw bytes (14). Output record: 1 byte (class 0/1). */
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
    if (hd[0] != 0x464D5442) { fprintf(stderr, "bad magic\n"); return 3; }
    int d_raw = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d_raw != 14 || k <= 0 || k > 32) { fprintf(stderr, "bad header\n"); return 3; }
    float w0 = *(float *)(hd + 4);
    const float *lin = (const float *)(hd + 5);
    const float *emb = lin + (long)d_raw * 256;
    long expected = 16 + 4L + 4L * d_raw * 256 * (1 + k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = calloc(k, sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d_raw) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d_raw); return 3; }
        float score = w0;
        memset(emb_sum, 0, k * sizeof(float));
        for (int j = 0; j < d_raw; j++) {
            unsigned char b = xi[j];
            score += lin[(long)j * 256 + b];
            const float *e = emb + ((long)j * 256 + b) * k;
            for (int f = 0; f < k; f++) emb_sum[f] += e[f];
        }
        float sum_emb = 0, sum_emb_sq = 0;
        for (int f = 0; f < k; f++) {
            sum_emb += emb_sum[f];
            sum_emb_sq += emb_sum[f] * emb_sum[f];
        }
        score += 0.5f * (sum_emb * sum_emb - sum_emb_sq);
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```