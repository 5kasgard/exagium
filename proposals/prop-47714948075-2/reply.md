```hypothesis
We propose a Factorization Machine family "label-fm". FMs model pairwise feature interactions via low-rank embeddings, which are crucial for tabular data like Adult where combinations (e.g., education × occupation) strongly predict income. With 14 fields and 256 categories each, a small embedding size (k=8) keeps inference fast (O(d·k)) while adding expressive power beyond linear models. If dev accuracy does not exceed label-linear (0.8524) or inference cost per item exceeds label-linear by >2×, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks (family label-fm).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Encodes all 14 features as categorical (256 values each). Learns global bias, linear weights,
and per-field-value embeddings of size k. Trained with Adam on logistic loss.
Hyperparameters (k, lr, epochs, batch) chosen on last 20% of train.in, then retrained on all.
Exported weights: magic 0x464D3130, d, k, C, w0, linear[d*256], embed[d*256*k] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid for tuning split
K_CHOICES = [4, 8, 16]
LR_CHOICES = [0.01, 0.03, 0.1]
EPOCH_CHOICES = [10, 20, 30]
BATCH = 64
VAL_FRACTION = 0.2  # last 20%


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def split_data(X, y, val_frac):
    n = X.shape[0]
    val_size = int(n * val_frac)
    train_size = n - val_size
    return (X[:train_size], y[:train_size]), (X[train_size:], y[train_size:])


def indices_from_bytes(X):
    """Convert (n, d) uint8 to (n, d) global indices in [0, d*256)."""
    d = X.shape[1]
    return (np.arange(d, dtype=np.int64) * 256 + X).astype(np.int32)


def fm_forward(indices, w0, w, V, k):
    """Compute FM scores for a batch.
    indices: (batch, d) int32
    Returns scores (batch,)"""
    batch, d = indices.shape
    # Linear term
    lin = w[indices].sum(axis=1)  # (batch,)
    # Interaction term: 0.5 * sum_f ( (sum_i v_if)^2 - sum_i v_if^2 )
    # V[indices] -> (batch, d, k)
    V_batch = V[indices]  # (batch, d, k)
    sum_v = V_batch.sum(axis=1)  # (batch, k)
    sum_v_sq = (V_batch * V_batch).sum(axis=1)  # (batch, k)
    inter = 0.5 * ((sum_v * sum_v - sum_v_sq).sum(axis=1))
    return w0 + lin + inter


def train_fm(X_tr, y_tr, X_val, y_val, k, lr, epochs, rng):
    d = X_tr.shape[1]
    D = d * 256
    # Initialize parameters
    w0 = 0.0
    w = np.zeros(D, dtype=np.float32)
    V = (rng.normal(0, 0.01, size=(D, k))).astype(np.float32)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    n_tr = X_tr.shape[0]
    idx_tr = indices_from_bytes(X_tr)
    idx_val = indices_from_bytes(X_val)
    best_val_acc = -1.0
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            batch_idx = order[s:s + BATCH]
            idx_b = idx_tr[batch_idx]  # (B, d)
            y_b = y_tr[batch_idx]      # (B,)
            # Forward
            scores = fm_forward(idx_b, w0, w, V, k)
            sig = 1.0 / (1.0 + np.exp(-scores))
            grad_score = (sig - y_b).astype(np.float32)  # (B,)
            # Gradients
            g_w0 = grad_score.mean()
            # Linear weights gradient: for each active index, add grad_score
            g_w = np.zeros_like(w)
            np.add.at(g_w, idx_b.ravel(), np.repeat(grad_score, d))
            g_w /= BATCH
            # Embedding gradients
            g_V = np.zeros_like(V)
            # For each sample and feature, compute (sum_v - V_i) * grad_score
            V_b = V[idx_b]  # (B, d, k)
            sum_v = V_b.sum(axis=1, keepdims=True)  # (B, 1, k)
            # grad_V_i = grad_score * (sum_v - V_i)
            grad_V_b = grad_score[:, None, None] * (sum_v - V_b)  # (B, d, k)
            # Accumulate
            np.add.at(g_V, idx_b.ravel(), grad_V_b.reshape(-1, k))
            g_V /= BATCH
            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            w0 -= lr * m_w0_hat / (np.sqrt(v_w0_hat) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            w -= lr * m_w_hat / (np.sqrt(v_w_hat) + eps)
            # V
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            m_V_hat = m_V / (1 - beta1 ** t)
            v_V_hat = v_V / (1 - beta2 ** t)
            V -= lr * m_V_hat / (np.sqrt(v_V_hat) + eps)
        # Validation accuracy
        val_scores = fm_forward(idx_val, w0, w, V, k)
        val_pred = (val_scores > 0).astype(np.int64)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = (w0.copy(), w.copy(), V.copy())
    return best_params, best_val_acc


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    d = card["input"]["bytes"]
    assert d == 14

    rng = np.random.default_rng(SEED)
    # Split for tuning
    (X_tr, y_tr), (X_val, y_val) = split_data(X, y, VAL_FRACTION)

    best_overall = None
    best_val_acc = -1.0
    best_k = None
    # Grid search
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for epochs in EPOCH_CHOICES:
                # Use a new RNG for each config to keep deterministic
                config_rng = np.random.default_rng(SEED + hash((k, lr, epochs)) % 2**32)
                params, val_acc = train_fm(X_tr, y_tr, X_val, y_val, k, lr, epochs, config_rng)
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_overall = params
                    best_k = k
    # Retrain on full data with best hyperparameters
    final_rng = np.random.default_rng(SEED + 12345)
    idx_full = indices_from_bytes(X)
    # We'll just run a few more epochs on full data starting from best params
    w0, w, V = best_overall
    # Fine-tune on full data for a few epochs (e.g., 5)
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    lr = 0.03  # fixed small lr for fine-tuning
    n_full = X.shape[0]
    for epoch in range(5):
        order = final_rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            batch_idx = order[s:s + BATCH]
            idx_b = idx_full[batch_idx]
            y_b = y[batch_idx]
            scores = fm_forward(idx_b, w0, w, V, best_k)
            sig = 1.0 / (1.0 + np.exp(-scores))
            grad_score = (sig - y_b).astype(np.float32)
            g_w0 = grad_score.mean()
            g_w = np.zeros_like(w)
            np.add.at(g_w, idx_b.ravel(), np.repeat(grad_score, d))
            g_w /= BATCH
            V_b = V[idx_b]
            sum_v = V_b.sum(axis=1, keepdims=True)
            grad_V_b = grad_score[:, None, None] * (sum_v - V_b)
            g_V = np.zeros_like(V)
            np.add.at(g_V, idx_b.ravel(), grad_V_b.reshape(-1, best_k))
            g_V /= BATCH
            t += 1
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            w0 -= lr * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            w -= lr * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            V -= lr * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    # Write weights
    # magic, d, k, C
    out = struct.pack("<4i", 0x464D3130, d, best_k, C)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label-fm family.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class (0 or 1).
 * Weights format: magic(0x464D3130), d, k, C, w0, linear[d*256], embed[d*256*k] (all float32 LE). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D3130) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d != 14 || C != 2 || k <= 0 || k > 64) { fprintf(stderr, "bad header\n"); return 3; }
    size_t expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *linear = p + 1;
    const float *embed = linear + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * k);
    float *sum_v_sq = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t reclen; const unsigned char *xi = next_rec(x, nx, &pos, &reclen);
        if ((int)reclen != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, reclen, d); return 3; }
        float score = w0;
        for (int f = 0; f < k; f++) { sum_v[f] = 0.0f; sum_v_sq[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            int idx = j * 256 + xi[j];
            score += linear[idx];
            const float *e = embed + (long)idx * k;
            for (int f = 0; f < k; f++) {
                float v = e[f];
                sum_v[f] += v;
                sum_v_sq[f] += v * v;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < k; f++) inter += sum_v[f] * sum_v[f] - sum_v_sq[f];
        score += 0.5f * inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```