```hypothesis
Family: label-cnn1d (1D CNN with global max pooling). The anomalies are local patterns (spikes, frequency changes) that a small convolutional network can detect better than a linear model. A 16-filter, kernel-3 CNN with global max pooling adds only ~100 parameters and should improve accuracy with minimal inference cost. If dev accuracy does not exceed label-linear, the family is not suitable for this task.
```
```python
"""label-cnn1d: 1D CNN with global max pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1d(16 filters, kernel=3, padding=1) -> ReLU -> GlobalMaxPool -> Linear(2).
Trained with Adam (lr=1e-3, L2=1e-4) on 80% train, validated on last 20% for early stopping, then retrained on all data.
Exported as float32: magic, d, F, K, C; mean[d], std[d]; conv_w[F*K], conv_b[F]; lin_w[F*C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
FILTERS = 16
KERNEL = 3
PADDING = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 200
PATIENCE = 10
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kernel, padding):
    # x: (N, L) -> (N, L, kernel)
    if padding:
        x = np.pad(x, ((0,0),(padding,padding)), mode='constant')
    return np.lib.stride_tricks.sliding_window_view(x, kernel, axis=1)

def softmax_cross_entropy(logits, y):
    # logits: (N, C), y: (N,)
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    N = logits.shape[0]
    loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(N), y] -= 1.0
    grad /= N
    return loss, grad

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)
    n = X.shape[0]
    val_size = n // 5  # last 20%
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    # Normalization on training split
    X_train = X[train_idx].astype(np.float32)
    X_val = X[val_idx].astype(np.float32)
    y_train = y[train_idx]
    y_val = y[val_idx]

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std

    # Initialize parameters
    conv_w = (rng.uniform(-1, 1, (FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    lin_w = (rng.uniform(-1, 1, (FILTERS, C)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_val_loss = float('inf')
    best_params = None
    best_epoch = 0
    wait = 0

    def forward(Xb):
        # Xb: (N, d)
        col = im2col(Xb, KERNEL, PADDING)          # (N, d, KERNEL)
        conv_out = col @ conv_w.T + conv_b          # (N, d, FILTERS)
        relu_out = np.maximum(conv_out, 0)
        pool_out = relu_out.max(axis=1)             # (N, FILTERS)
        logits = pool_out @ lin_w + lin_b           # (N, C)
        return logits, pool_out, relu_out, col

    def backward(grad_logits, pool_out, relu_out, col, Xb):
        # grad_logits: (N, C)
        grad_lin_w = pool_out.T @ grad_logits       # (FILTERS, C)
        grad_lin_b = grad_logits.sum(axis=0)        # (C,)
        grad_pool = grad_logits @ lin_w.T           # (N, FILTERS)

        # Global max pool backward: route gradient to max positions
        grad_relu = np.zeros_like(relu_out)
        max_pos = relu_out.argmax(axis=1)           # (N, FILTERS)
        for i in range(FILTERS):
            grad_relu[np.arange(grad_pool.shape[0]), max_pos[:, i], i] = grad_pool[:, i]

        # ReLU backward
        grad_conv = grad_relu * (relu_out > 0)

        # Conv backward
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = grad_conv.sum(axis=(0,1))
        for i in range(KERNEL):
            grad_conv_w[:, i] = (col[:, :, i].T @ grad_conv).sum(axis=0)  # (FILTERS,)
        # L2
        grad_conv_w += L2 * conv_w
        grad_lin_w += L2 * lin_w

        return [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(len(train_idx))
        for s in range(0, len(train_idx), BATCH):
            idx = order[s:s+BATCH]
            Xb = X_train[idx]
            yb = y_train[idx]

            logits, pool_out, relu_out, col = forward(Xb)
            loss, grad_logits = softmax_cross_entropy(logits, yb)
            grads = backward(grad_logits, pool_out, relu_out, col, Xb)

            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Validation
        logits_val, _, _, _ = forward(X_val)
        val_loss, _ = softmax_cross_entropy(logits_val, y_val)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_params = [p.copy() for p in params]
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    # Retrain on full data for best_epoch+1 epochs
    mean_full = X.astype(np.float32).mean(axis=0)
    std_full = X.astype(np.float32).std(axis=0)
    std_full[std_full == 0] = 1.0
    X_full = (X.astype(np.float32) - mean_full) / std_full
    y_full = y

    # Re-initialize with best_params
    conv_w, conv_b, lin_w, lin_b = best_params
    params = [conv_w, conv_b, lin_w, lin_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb = X_full[idx]
            yb = y_full[idx]

            logits, pool_out, relu_out, col = forward(Xb)
            loss, grad_logits = softmax_cross_entropy(logits, yb)
            grads = backward(grad_logits, pool_out, relu_out, col, Xb)

            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    conv_w, conv_b, lin_w, lin_b = params
    magic = 0x314E4E43  # 'CNN1'
    header = struct.pack("<5i", magic, d, FILTERS, KERNEL, C)
    body = (mean_full.astype("<f4").tobytes() +
            std_full.astype("<f4").tobytes() +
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
 * Input record: 64 bytes. Output: one byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x314E4E43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (d + d + F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F * K;
    const float *lin_w  = conv_b + F;
    const float *lin_b  = lin_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pool_out = malloc(sizeof(float) * F);
    float *logits   = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        float xn[64];
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // Conv1d with padding=1, kernel=3
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            float max_val = -1e30f;
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1; // padding=1
                    if (idx >= 0 && idx < d) sum += xn[idx] * w[kk];
                }
                float relu = sum > 0 ? sum : 0;
                if (relu > max_val) max_val = relu;
            }
            pool_out[f] = max_val;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * lin_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```