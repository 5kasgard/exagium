```hypothesis
Family: label-cnn1d. A tiny 1D CNN (16 filters, kernel 3, ReLU, global average pooling, linear) captures local anomalies (spikes, level shifts, frequency changes) better than a linear model. The model adds only ~2000 FLOPs/item, so CPU cost stays low. If dev accuracy does not exceed label-linear by ≥0.5%, the extra complexity is not justified.
```
```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(F=16, K=3, padding=1) -> ReLU -> GlobalAvgPool -> Linear(2).
Deterministic (seed 1), single thread, Adam, L2=1e-4, batch=64, epochs=50.
Weights format: magic 0x434E4E31, d,F,K,C; float32 mean[d], std[d], conv_w[F,K], conv_b[F], lin_w[F,C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR_CANDIDATES = [1e-3, 3e-3, 1e-2]
L2 = 1e-4
BATCH = 64
EPOCHS_GRID = 30
EPOCHS_FINAL = 50
F = 16          # number of filters
K = 3           # kernel size (odd, padding=1)
PAD = K // 2
C = 2           # classes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    return (X - mean) / std

def forward(conv_w, conv_b, lin_w, lin_b, X):
    """X: (n, d) normalized float32. Returns logits (n, C)."""
    n, d = X.shape
    # im2col for convolution
    col = np.zeros((n, F, d, K), dtype=np.float32)
    for f in range(F):
        for k in range(K):
            idx = np.arange(d) + k - PAD
            idx = np.clip(idx, 0, d-1)
            col[:, f, :, k] = X[:, idx]
    # conv: (n, F, d) = sum_k col * w + b
    conv_out = np.einsum('nfdk,fk->nfd', col, conv_w) + conv_b.reshape(1, F, 1)
    relu_out = np.maximum(conv_out, 0)
    pool = relu_out.mean(axis=2)           # (n, F)
    logits = pool @ lin_w + lin_b          # (n, C)
    return logits, relu_out, pool

def loss_grad(logits, y):
    """Cross-entropy loss gradient wrt logits. Returns (n, C)."""
    n = logits.shape[0]
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n

def backward(X, relu_out, pool, grad_logits, conv_w, lin_w):
    """Compute gradients for all parameters. Returns grads dict."""
    n, d = X.shape
    # grad_lin_w: (F, C), grad_lin_b: (C)
    grad_lin_w = pool.T @ grad_logits
    grad_lin_b = grad_logits.sum(axis=0)
    # grad_pool: (n, F)
    grad_pool = grad_logits @ lin_w.T
    # grad_relu_out: (n, F, d) = grad_pool / d
    grad_relu_out = grad_pool[:, :, np.newaxis] / d
    # grad_conv_out: (n, F, d) = grad_relu_out * (conv_out > 0)
    # we don't have conv_out stored, but relu_out > 0 is same
    grad_conv_out = grad_relu_out * (relu_out > 0)
    # grad_conv_w: (F, K)
    grad_conv_w = np.zeros((F, K), dtype=np.float32)
    grad_conv_b = grad_conv_out.sum(axis=(0, 2))
    # im2col again for X
    for f in range(F):
        for k in range(K):
            idx = np.arange(d) + k - PAD
            idx = np.clip(idx, 0, d-1)
            Xk = X[:, idx]                 # (n,)
            grad_conv_w[f, k] = np.sum(grad_conv_out[:, f, :] * Xk)
    # L2 regularization added later in update
    return grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b

def evaluate(conv_w, conv_b, lin_w, lin_b, X, y):
    logits, _, _ = forward(conv_w, conv_b, lin_w, lin_b, X)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def train_model(X_train, y_train, X_val, y_val, lr, epochs, rng):
    n, d = X_train.shape
    # He initialization
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    lin_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    best_val = -1
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb = X_train[idx]
            yb = y_train[idx]
            logits, relu_out, pool = forward(conv_w, conv_b, lin_w, lin_b, Xb)
            grad_logits = loss_grad(logits, yb)
            g_conv_w, g_conv_b, g_lin_w, g_lin_b = backward(Xb, relu_out, pool, grad_logits, conv_w, lin_w)
            grads = [g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            # L2 regularization
            grads[0] += L2 * conv_w
            grads[2] += L2 * lin_w
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        val_acc = evaluate(conv_w, conv_b, lin_w, lin_b, X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    # load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # split last 20% for validation (tuning split)
    split = int(0.8 * n)
    idx = np.arange(n)
    train_idx, val_idx = idx[:split], idx[split:]
    X_train_full, y_train_full = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    # compute normalization on training split
    mean = X_train_full.mean(axis=0).astype(np.float32)
    std = X_train_full.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_train_norm = normalize(X_train_full.astype(np.float32), mean, std)
    X_val_norm = normalize(X_val.astype(np.float32), mean, std)
    rng = np.random.default_rng(SEED)
    # grid search over learning rates
    best_lr = LR_CANDIDATES[0]
    best_val_acc = -1
    for lr in LR_CANDIDATES:
        params, val_acc = train_model(X_train_norm, y_train_full, X_val_norm, y_val, lr, EPOCHS_GRID, rng)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_lr = lr
            best_params_grid = params
    # retrain on all data with best lr
    mean_all = X.mean(axis=0).astype(np.float32)
    std_all = X.std(axis=0).astype(np.float32)
    std_all[std_all == 0] = 1.0
    X_all_norm = normalize(X.astype(np.float32), mean_all, std_all)
    final_params, _ = train_model(X_all_norm, y, X_all_norm, y, best_lr, EPOCHS_FINAL, rng)
    conv_w, conv_b, lin_w, lin_b = final_params
    # write weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5I", magic, d, F, K, C)
    body = (mean_all.astype("<f4").tobytes() +
            std_all.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 3 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    int PAD = K / 2;
    long expected = 20 + 4L * (d + d + F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * F * d);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* normalize */
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];
        /* convolution + ReLU */
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int j = 0; j < d; j++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - PAD;
                    if (idx >= 0 && idx < d) sum += w[kk] * norm[idx];
                }
                conv_out[f * d + j] = sum > 0 ? sum : 0;
            }
        }
        /* global average pooling */
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += conv_out[f * d + j];
            pool[f] = sum / d;
        }
        /* linear layer */
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * lin_w[f * C + c];
            logits[c] = sum;
        }
        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```