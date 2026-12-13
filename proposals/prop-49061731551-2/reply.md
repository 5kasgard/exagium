```hypothesis
Factorization Machine (FM) with latent dimension k=4 captures pairwise feature interactions efficiently. Adult's 14 features (each 0–255) yield ~18k parameters; training with Adam on the full dataset should beat linear (0.8524) by modeling interactions while inference stays fast (O(d²k) per item). If dev accuracy ≤ 0.855, the gain over linear is insufficient.
```

```python
"""Factorization Machine (degree 2) for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weight format: magic 0x464D3231, int32 d, k, C; float32 w0, w[d*256], V[d*256*k]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (will be tuned on last 20% of train.in)
K_CHOICES = [4, 8]
LR_CHOICES = [0.01, 0.03]
L2_CHOICES = [1e-4, 1e-3]
SEED = 1
BATCH = 256
TUNE_EPOCHS = 5
FINAL_EPOCHS = 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fm_forward(X_batch, w0, w, V, k):
    """X_batch: (B, d) uint8. Returns scores (B,) and latent sums (B, k)."""
    B, d = X_batch.shape
    scores = np.full(B, w0, dtype=np.float32)
    acc = np.zeros((B, k), dtype=np.float32)
    for j in range(d):
        idx = X_batch[:, j] + j * 256
        scores += w[idx]
        acc += V[idx]
    # interaction term: 0.5 * (sum(acc)^2 - sum(acc^2))
    sum_acc = acc.sum(axis=1)
    sum_sq = (acc * acc).sum(axis=1)
    scores += 0.5 * (sum_acc * sum_acc - sum_sq)
    return scores, acc

def fm_backward(X_batch, y_batch, scores, acc, w0, w, V, k, l2):
    """Compute gradients for a minibatch. Returns (g_w0, g_w, g_V)."""
    B, d = X_batch.shape
    # Logistic loss gradient: sigmoid(score) - y
    sig = 1.0 / (1.0 + np.exp(-scores))
    g = (sig - y_batch).astype(np.float32)  # (B,)
    g_w0 = g.mean()
    g_w = np.zeros_like(w)
    g_V = np.zeros_like(V)
    # Interaction gradient: for each feature j, value v:
    # d/dV_{j,v,f} = sum_{i where x_{i,j}=v} g_i * (acc_{i,f} - V_{j,v,f})
    # We'll compute per feature.
    for j in range(d):
        vals = X_batch[:, j]
        idx = vals + j * 256
        # unique values in this batch
        for v in np.unique(vals):
            mask = (vals == v)
            if not mask.any():
                continue
            g_mask = g[mask]          # (m,)
            acc_mask = acc[mask]      # (m, k)
            idx_v = v + j * 256
            # gradient for w
            g_w[idx_v] = g_mask.mean() + l2 * w[idx_v]
            # gradient for V
            # For each factor f: sum_i g_i * (acc_{i,f} - V_{idx_v,f}) / B + l2 * V_{idx_v,f}
            for f in range(k):
                g_V[idx_v, f] = np.mean(g_mask * (acc_mask[:, f] - V[idx_v, f])) + l2 * V[idx_v, f]
    return g_w0, g_w, g_V

def train_fm(X, y, k, lr, l2, epochs, rng):
    n, d = X.shape
    w0 = 0.0
    w = np.zeros(d * 256, dtype=np.float32)
    V = (rng.normal(0, 0.01, (d * 256, k))).astype(np.float32)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            scores, acc = fm_forward(Xb, w0, w, V, k)
            g_w0, g_w, g_V = fm_backward(Xb, yb, scores, acc, w0, w, V, k, l2)
            t += 1
            # Adam update
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            w0 -= lr * m_w0_hat / (np.sqrt(v_w0_hat) + eps)

            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            w -= lr * m_w_hat / (np.sqrt(v_w_hat) + eps)

            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            m_V_hat = m_V / (1 - beta1 ** t)
            v_V_hat = v_V / (1 - beta2 ** t)
            V -= lr * m_V_hat / (np.sqrt(v_V_hat) + eps)
    return w0, w, V

def eval_acc(X, y, w0, w, V, k):
    scores, _ = fm_forward(X, w0, w, V, k)
    preds = (scores > 0).astype(np.int64)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # Split: last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_model = None

    # Grid search on tuning split
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                model = train_fm(X_train, y_train, k, lr, l2, TUNE_EPOCHS, rng)
                acc = eval_acc(X_tune, y_tune, *model, k)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (k, lr, l2)
                    best_model = model

    # Retrain on full data with best params
    k, lr, l2 = best_params
    final_model = train_fm(X, y, k, lr, l2, FINAL_EPOCHS, rng)

    # Write weights
    w0, w, V = final_model
    magic = 0x464D3231  # "FM21"
    header = struct.pack("<4i", magic, d, k, C)
    body = struct.pack("<f", w0) + w.astype("<f4").tobytes() + V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class (0/1). */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d != 14 || k <= 0 || k > 16) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *V = w + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = calloc(k, sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float score = w0;
        memset(acc, 0, k * sizeof(float));
        for (int j = 0; j < d; j++) {
            int idx = xi[j] + j * 256;
            score += w[idx];
            const float *v = V + (long)idx * k;
            for (int f = 0; f < k; f++) acc[f] += v[f];
        }
        float sum = 0.0f, sum_sq = 0.0f;
        for (int f = 0; f < k; f++) {
            sum += acc[f];
            sum_sq += acc[f] * acc[f];
        }
        score += 0.5f * (sum * sum - sum_sq);
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```