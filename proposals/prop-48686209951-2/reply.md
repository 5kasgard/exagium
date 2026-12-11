```hypothesis
Factorization Machine (FM) with low-rank embeddings captures pairwise feature interactions
missing in linear models, while staying fast at inference via the sum‑of‑embeddings trick.
Adult’s mixed ordinal/categorical features (already quantized to 256 bins) suit FM well.
If dev accuracy ≤ 0.8524 (label‑linear) the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks (binary).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Trains on all data after choosing hyperparameters on last 20% of train.in (file order).
Exports: int32 magic 0x464D0001, d, k, C; float32 w0, W[d][256], V[d][256][k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid (searched on tuning split)
K_CHOICES = [4, 8, 16]
LR_CHOICES = [1e-3, 3e-3, 1e-2]
L2_CHOICES = [1e-4, 1e-5]
BATCH = 64
MAX_EPOCHS = 50
SAMPLES_PER_EPOCH = 600000  # same as label-linear


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def predict_score(X, w0, W, V, k):
    """X: (n, d) uint8. Returns scores (n,) float32."""
    n, d = X.shape
    scores = np.full(n, w0, dtype=np.float32)
    # linear term
    for j in range(d):
        scores += W[j, X[:, j]]
    if k:
        # interaction term via sum_e trick
        sum_e = np.zeros((n, k), dtype=np.float32)
        sum_sq = np.zeros(n, dtype=np.float32)
        for j in range(d):
            v = V[j, X[:, j]]          # (n, k)
            sum_e += v
            sum_sq += np.sum(v * v, axis=1)
        dot_sum = np.sum(sum_e * sum_e, axis=1)
        scores += 0.5 * (dot_sum - sum_sq)
    return scores


def train_model(X_tr, y_tr, X_val, y_val, k, lr, l2, rng):
    n, d = X_tr.shape
    C = 2
    # init
    w0 = np.float32(0.0)
    W = np.zeros((d, 256), dtype=np.float32)
    V = rng.normal(0, 0.01, size=(d, 256, k)).astype(np.float32)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    steps_per_epoch = max(1, n // BATCH)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES_PER_EPOCH / n))
    best_val_acc = -1.0
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_tr[idx]
            yb = y_tr[idx]
            bsz = len(yb)
            # forward
            scores = np.full(bsz, w0, dtype=np.float32)
            for j in range(d):
                scores += W[j, xb[:, j]]
            if k:
                sum_e = np.zeros((bsz, k), dtype=np.float32)
                sum_sq = np.zeros(bsz, dtype=np.float32)
                for j in range(d):
                    v = V[j, xb[:, j]]
                    sum_e += v
                    sum_sq += np.sum(v * v, axis=1)
                dot_sum = np.sum(sum_e * sum_e, axis=1)
                scores += 0.5 * (dot_sum - sum_sq)
            p = sigmoid(scores)
            # gradients
            grad = (p - yb).astype(np.float32)  # (bsz,)
            # w0
            g_w0 = grad.mean() + l2 * w0
            # W
            g_W = np.zeros_like(W)
            for j in range(d):
                np.add.at(g_W[j], xb[:, j], grad)
            g_W /= bsz
            g_W += l2 * W
            # V
            g_V = np.zeros_like(V)
            if k:
                # compute sum_e for the batch
                sum_e_batch = np.zeros((bsz, k), dtype=np.float32)
                for j in range(d):
                    sum_e_batch += V[j, xb[:, j]]
                for j in range(d):
                    v_j = V[j, xb[:, j]]          # (bsz, k)
                    # interaction gradient for feature j: grad * (sum_e_batch - v_j)
                    inter_grad = grad[:, None] * (sum_e_batch - v_j)  # (bsz, k)
                    np.add.at(g_V[j], xb[:, j], inter_grad)
                g_V /= bsz
                g_V += l2 * V
            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            m_hat = m_w0 / (1 - beta1 ** t)
            v_hat = v_w0 / (1 - beta2 ** t)
            w0 -= lr * m_hat / (np.sqrt(v_hat) + eps)
            # W
            m_W = beta1 * m_W + (1 - beta1) * g_W
            v_W = beta2 * v_W + (1 - beta2) * g_W * g_W
            m_hat_W = m_W / (1 - beta1 ** t)
            v_hat_W = v_W / (1 - beta2 ** t)
            W -= lr * m_hat_W / (np.sqrt(v_hat_W) + eps)
            # V
            if k:
                m_V = beta1 * m_V + (1 - beta1) * g_V
                v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
                m_hat_V = m_V / (1 - beta1 ** t)
                v_hat_V = v_V / (1 - beta2 ** t)
                V -= lr * m_hat_V / (np.sqrt(v_hat_V) + eps)
        # validation accuracy
        val_scores = predict_score(X_val, w0, W, V, k)
        val_pred = (val_scores > 0).astype(np.int64)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = (w0.copy(), W.copy(), V.copy())
    # restore best
    w0, W, V = best_params
    return w0, W, V, best_val_acc


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    n = X.shape[0]
    # split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]
    rng = np.random.default_rng(SEED)
    best_overall = None
    best_acc = -1.0
    best_cfg = None
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                w0, W, V, val_acc = train_model(X_tr, y_tr, X_val, y_val, k, lr, l2, rng)
                if val_acc > best_acc:
                    best_acc = val_acc
                    best_cfg = (k, lr, l2)
                    best_overall = (w0, W, V)
    k, lr, l2 = best_cfg
    # retrain on all data with best config
    rng = np.random.default_rng(SEED)
    w0, W, V, _ = train_model(X, y, X_val, y_val, k, lr, l2, rng)  # validation set unused but kept for API
    # write weights.bin
    magic = 0x464D0001
    header = struct.pack("<4i", magic, d, k, C)
    out = header
    out += struct.pack("<f", w0)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Each input record is d bytes (d=14). Output is one byte: class index (0 or 1). */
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
    if (hd[0] != 0x464D0001) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d != 14 || C != 2 || k < 0 || k > 32) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + 4 + (size_t)d * 256 * 4 + (size_t)d * 256 * k * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float w0 = *p++;
    const float *W = p; p += (size_t)d * 256;
    const float *V = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_e = k ? (float *)malloc(k * sizeof(float)) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float score = w0;
        for (int j = 0; j < d; j++) score += W[j * 256 + xi[j]];
        if (k) {
            memset(sum_e, 0, k * sizeof(float));
            float sum_sq = 0.0f;
            for (int j = 0; j < d; j++) {
                const float *v = V + ((size_t)j * 256 + xi[j]) * k;
                for (int u = 0; u < k; u++) {
                    float val = v[u];
                    sum_e[u] += val;
                    sum_sq += val * val;
                }
            }
            float dot_sum = 0.0f;
            for (int u = 0; u < k; u++) dot_sum += sum_e[u] * sum_e[u];
            score += 0.5f * (dot_sum - sum_sq);
        }
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```