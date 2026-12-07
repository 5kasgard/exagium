```hypothesis
Factorization Machine (label-fm) with one-hot encoding for all 14 columns (256 categories each) and a low-rank interaction matrix (k=8). Captures pairwise feature interactions (e.g., education × occupation) that linear models miss, while inference stays fast (O(d·k) per item). If dev accuracy ≤ 0.8524 (label-linear) or inference cost ≥ 2325 Ir/item (label-mlp16), the family does not justify its complexity.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes each of the d=14 bytes as one-hot over 256 values (3584 features).
FM: w0 + sum w_i x_i + sum_{i<j} <v_i, v_j> x_i x_j, v_i in R^k.
Binary cross-entropy, Adam, minibatch 256, epochs 20. Hyperparameters chosen on last 20% of train."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 256
MAX_EPOCHS = 20
VAL_FRACTION = 0.2

# Hyperparameter grid for validation
GRID = {
    'k': [4, 8, 16],
    'lr': [0.01, 0.003, 0.001],
    'l2': [1e-4, 1e-3, 1e-2],
}


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def one_hot_indices(X, d, n_vals=256):
    """X: (n, d) uint8 -> indices (n, d) where each is column*256 + value."""
    return X.astype(np.int32) + (np.arange(d, dtype=np.int32) * n_vals)


def fm_forward(indices, w0, w, V, k):
    """indices: (batch, d) int32. Returns scores (batch,)."""
    batch, d = indices.shape
    # Linear term
    lin = w0 + np.sum(w[indices], axis=1)  # (batch,)
    # Interaction term via sum-of-vectors trick
    # Gather embeddings: (batch, d, k)
    emb = V[indices]  # (batch, d, k)
    sum_emb = np.sum(emb, axis=1)  # (batch, k)
    sum_sq_emb = np.sum(emb * emb, axis=1)  # (batch, k)
    inter = 0.5 * np.sum(sum_emb * sum_emb - sum_sq_emb, axis=1)  # (batch,)
    return lin + inter


def fm_backward(indices, scores, y, w0, w, V, k, l2, lr, m_w0, v_w0, m_w, v_w, m_V, v_V, t):
    """SGD with Adam. Updates parameters in-place."""
    batch, d = indices.shape
    # Gradient of loss w.r.t. scores (sigmoid cross-entropy)
    # loss = log(1 + exp(-y * s)) with y in {+1, -1}
    y_pm = 2.0 * y - 1.0  # (batch,)
    sig = 1.0 / (1.0 + np.exp(-y_pm * scores))
    grad_score = -y_pm * (1.0 - sig)  # (batch,)

    # Linear gradients
    grad_w0 = np.mean(grad_score)
    # w gradients: for each feature, sum grad_score over batch where feature active
    # We'll accumulate via scatter add
    grad_w = np.zeros_like(w)
    np.add.at(grad_w, indices.ravel(), np.repeat(grad_score, d))
    grad_w /= batch
    grad_w += l2 * w

    # V gradients: for each feature, grad_score * (sum_emb - emb_i)
    sum_emb = np.sum(V[indices], axis=1)  # (batch, k)
    # For each feature in each sample: grad = grad_score * (sum_emb - emb_i)
    grad_V = np.zeros_like(V)
    # We can loop over d (14) for clarity
    for j in range(d):
        feat = indices[:, j]  # (batch,)
        emb_j = V[feat]  # (batch, k)
        g = (grad_score[:, None] * (sum_emb - emb_j))  # (batch, k)
        np.add.at(grad_V, feat, g)
    grad_V /= batch
    grad_V += l2 * V

    # Adam updates
    t += 1
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    # w0
    m_w0 = beta1 * m_w0 + (1 - beta1) * grad_w0
    v_w0 = beta2 * v_w0 + (1 - beta2) * (grad_w0 * grad_w0)
    m_hat = m_w0 / (1 - beta1 ** t)
    v_hat = v_w0 / (1 - beta2 ** t)
    w0 -= lr * m_hat / (np.sqrt(v_hat) + eps)

    # w
    m_w = beta1 * m_w + (1 - beta1) * grad_w
    v_w = beta2 * v_w + (1 - beta2) * (grad_w * grad_w)
    m_hat = m_w / (1 - beta1 ** t)
    v_hat = v_w / (1 - beta2 ** t)
    w -= lr * m_hat / (np.sqrt(v_hat) + eps)

    # V
    m_V = beta1 * m_V + (1 - beta1) * grad_V
    v_V = beta2 * v_V + (1 - beta2) * (grad_V * grad_V)
    m_hat = m_V / (1 - beta1 ** t)
    v_hat = v_V / (1 - beta2 ** t)
    V -= lr * m_hat / (np.sqrt(v_hat) + eps)

    return w0, w, V, m_w0, v_w0, m_w, v_w, m_V, v_V, t


def train_fm(X_idx, y, k, lr, l2, epochs, rng, val_idx=None, val_y=None):
    """Train FM, optionally with validation. Returns best (w0, w, V) and best val acc."""
    n, d = X_idx.shape
    num_feat = d * 256
    w0 = 0.0
    w = np.zeros(num_feat, dtype=np.float32)
    V = rng.normal(0, 0.01, size=(num_feat, k)).astype(np.float32)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    best_val_acc = -1.0
    best_params = None

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            batch_idx = X_idx[idx]
            batch_y = y[idx]
            scores = fm_forward(batch_idx, w0, w, V, k)
            w0, w, V, m_w0, v_w0, m_w, v_w, m_V, v_V, t = fm_backward(
                batch_idx, scores, batch_y, w0, w, V, k, l2, lr,
                m_w0, v_w0, m_w, v_w, m_V, v_V, t
            )
        if val_idx is not None:
            val_scores = fm_forward(val_idx, w0, w, V, k)
            val_pred = (val_scores > 0).astype(np.int64)
            val_acc = np.mean(val_pred == val_y)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_params = (w0.copy(), w.copy(), V.copy())
    if best_params is not None:
        return best_params, best_val_acc
    return (w0, w, V), -1.0


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Convert to one-hot indices
    X_idx = one_hot_indices(X_bytes, d)

    # Split: last 20% for validation
    val_start = int(n * (1 - VAL_FRACTION))
    train_idx, val_idx = X_idx[:val_start], X_idx[val_start:]
    train_y, val_y = y[:val_start], y[val_start:]

    rng = np.random.default_rng(SEED)

    # Grid search
    best_val_acc = -1.0
    best_cfg = None
    best_params = None
    for k in GRID['k']:
        for lr in GRID['lr']:
            for l2 in GRID['l2']:
                # Train on train split
                params, val_acc = train_fm(train_idx, train_y, k, lr, l2, MAX_EPOCHS, rng, val_idx, val_y)
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_cfg = (k, lr, l2)
                    best_params = params
    print(f"Best config: k={best_cfg[0]}, lr={best_cfg[1]}, l2={best_cfg[2]}, val_acc={best_val_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best config
    k, lr, l2 = best_cfg
    final_params, _ = train_fm(X_idx, y, k, lr, l2, MAX_EPOCHS, rng)
    w0, w, V = final_params

    # Save weights
    # Format: magic, num_feat, k, num_classes, w0, w[num_feat], V[num_feat * k]
    magic = 0x464D4C31  # 'FML1'
    num_feat = d * 256
    num_classes = 2
    out = struct.pack("<4i", magic, num_feat, k, num_classes)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class (0 or 1). */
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
    if (hd[0] != 0x464D4C31) { fprintf(stderr, "bad magic\n"); return 3; }
    int num_feat = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || num_feat != 14 * 256) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16 + 4L * (1 + num_feat + (long)num_feat * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *V = p + 1 + num_feat;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * k);
    float *emb_sq = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if (rec_len != 14) { fprintf(stderr, "item %ld is %u bytes, not 14\n", i, rec_len); return 3; }

        // Linear term
        float score = w0;
        for (int j = 0; j < 14; j++) {
            int feat = j * 256 + xi[j];
            score += w[feat];
        }

        // Interaction term: sum_emb^2 - sum_emb_sq
        memset(emb_sum, 0, k * sizeof(float));
        memset(emb_sq, 0, k * sizeof(float));
        for (int j = 0; j < 14; j++) {
            int feat = j * 256 + xi[j];
            const float *v = V + (long)feat * k;
            for (int u = 0; u < k; u++) {
                float val = v[u];
                emb_sum[u] += val;
                emb_sq[u] += val * val;
            }
        }
        float inter = 0.0f;
        for (int u = 0; u < k; u++) {
            inter += emb_sum[u] * emb_sum[u] - emb_sq[u];
        }
        score += 0.5f * inter;

        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }

    free(emb_sum); free(emb_sq); free(wb); if (x) free(x);
    return 0;
}
```