```hypothesis
We propose a 1D CNN family (label-cnn1d) with 8 filters of size 3, ReLU, global max pooling, and a linear output. This architecture captures local temporal patterns (spikes, level shifts, frequency changes) with weight sharing across positions, providing translation invariance and far fewer parameters than label-linear's per-position lookup tables. It should achieve higher dev accuracy by modeling local anomaly signatures. If dev accuracy does not exceed label-linear, the hypothesis fails.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (64) -> norm -> Conv1D(8 filters, kernel=3, pad=same) -> ReLU
-> GlobalMaxPool -> Linear(2) -> logits. Trained with Adam, L2, deterministic."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split (last 20% of train)
LR_GRID = [0.01, 0.003, 0.001]
EPOCH_GRID = [20, 50, 100]
BATCH = 64
L2 = 1e-4
SEED = 1
VAL_FRACTION = 0.2
MAGIC = 0x434E4E31  # 'CNN1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(x):
    # x: uint8 (N, 64) -> float32 [-1, 1]
    return (x.astype(np.float32) - 127.5) / 127.5

def conv1d_forward(x, W, b):
    # x: (N, L), W: (F, K), b: (F)
    N, L = x.shape
    F, K = W.shape
    pad = K // 2
    x_pad = np.pad(x, ((0,0),(pad,pad)), mode='constant')
    windows = np.lib.stride_tricks.sliding_window_view(x_pad, K, axis=1)  # (N, L, K)
    windows = windows.reshape(-1, K)
    out = windows @ W.T + b  # (N*L, F)
    return out.reshape(N, L, F)

def conv1d_backward(x, W, b, grad_out):
    # grad_out: (N, L, F)
    N, L = x.shape
    F, K = W.shape
    pad = K // 2
    x_pad = np.pad(x, ((0,0),(pad,pad)), mode='constant')
    windows = np.lib.stride_tricks.sliding_window_view(x_pad, K, axis=1).reshape(-1, K)
    grad_out_flat = grad_out.reshape(-1, F)
    # dW = grad_out_flat.T @ windows  (F, K)
    dW = grad_out_flat.T @ windows
    db = grad_out_flat.sum(axis=0)
    # dx_pad = grad_out_flat @ W  (N*L, K) -> need to map back to x_pad
    dx_pad_flat = grad_out_flat @ W  # (N*L, K)
    dx_pad = np.zeros_like(x_pad)
    # accumulate gradients for each window position
    for k in range(K):
        dx_pad[:, k:k+L] += dx_pad_flat[:, k].reshape(N, L)
    dx = dx_pad[:, pad:pad+L]
    return dx, dW, db

def maxpool_forward(x):
    # x: (N, L, F) -> (N, F), also return argmax indices
    idx = x.argmax(axis=1)
    out = x[np.arange(x.shape[0])[:,None], idx, np.arange(x.shape[2])]
    return out, idx

def maxpool_backward(grad_out, idx, shape):
    # grad_out: (N, F), idx: (N, F), shape: (N, L, F)
    N, L, F = shape
    grad_in = np.zeros(shape, dtype=np.float32)
    grad_in[np.arange(N)[:,None], idx, np.arange(F)] = grad_out
    return grad_in

def linear_forward(x, W, b):
    return x @ W + b

def linear_backward(x, W, b, grad_out):
    dW = x.T @ grad_out
    db = grad_out.sum(axis=0)
    dx = grad_out @ W.T
    return dx, dW, db

def softmax_cross_entropy(logits, y):
    # logits: (N, C), y: (N,)
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    N = logits.shape[0]
    loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(N), y] -= 1.0
    grad /= N
    return loss, grad, probs

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def train_model(X, y, lr, epochs, rng):
    N, L = X.shape
    F, K, C = 8, 3, 2
    # Init
    W_conv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_fc = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for epoch in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]
            yy = y[idx]
            # Forward
            conv_out = conv1d_forward(x, W_conv, b_conv)
            relu_out = np.maximum(conv_out, 0)
            pool_out, pool_idx = maxpool_forward(relu_out)
            logits = linear_forward(pool_out, W_fc, b_fc)
            loss, grad_logits, _ = softmax_cross_entropy(logits, yy)
            # Backward
            grad_pool, dW_fc, db_fc = linear_backward(pool_out, W_fc, b_fc, grad_logits)
            grad_relu = maxpool_backward(grad_pool, pool_idx, relu_out.shape)
            grad_relu[relu_out <= 0] = 0
            grad_conv, dW_conv, db_conv = conv1d_backward(x, W_conv, b_conv, grad_relu)
            # L2 regularization gradients
            dW_conv += L2 * W_conv
            dW_fc += L2 * W_fc
            # Adam update
            grads = [dW_conv, db_conv, dW_fc, db_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return params

def evaluate(params, X, y):
    W_conv, b_conv, W_fc, b_fc = params
    conv_out = conv1d_forward(X, W_conv, b_conv)
    relu_out = np.maximum(conv_out, 0)
    pool_out, _ = maxpool_forward(relu_out)
    logits = linear_forward(pool_out, W_fc, b_fc)
    return accuracy(logits, y)

def pack_weights(params):
    W_conv, b_conv, W_fc, b_fc = params
    # Order: W_conv (F*K), b_conv (F), W_fc (F*C), b_fc (C)
    blob = struct.pack("<4i", MAGIC, 64, 8, 2)  # magic, L, F, C (K=3 fixed)
    blob += W_conv.astype("<f4").tobytes()
    blob += b_conv.astype("<f4").tobytes()
    blob += W_fc.astype("<f4").tobytes()
    blob += b_fc.astype("<f4").tobytes()
    return blob

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = normalize(X_bytes)
    N = X.shape[0]
    val_size = int(N * VAL_FRACTION)
    train_X, val_X = X[:-val_size], X[-val_size:]
    train_y, val_y = y[:-val_size], y[-val_size:]

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_cfg = None

    for lr in LR_GRID:
        for epochs in EPOCH_GRID:
            # Train on train split
            params = train_model(train_X, train_y, lr, epochs, rng)
            acc = evaluate(params, val_X, val_y)
            if acc > best_acc:
                best_acc = acc
                best_params = params
                best_cfg = (lr, epochs)

    # Retrain on all data with best config
    lr, epochs = best_cfg
    rng = np.random.default_rng(SEED)  # reset for determinism
    final_params = train_model(X, y, lr, epochs, rng)

    open(sys.argv[4], "wb").write(pack_weights(final_params))

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * 1D CNN: 64 input -> Conv1D(8 filters, kernel=3, pad=same) -> ReLU
 * -> GlobalMaxPool -> Linear(2) -> argmax class (0/1). */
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
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int L = hd[1], F = hd[2], C = hd[3];
    const int K = 3;
    if (L != 64 || F != 8 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + 4L * (F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *W_conv = p; p += F * K;
    const float *b_conv = p; p += F;
    const float *W_fc = p; p += F * C;
    const float *b_fc = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *conv_out = malloc(L * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }

        // Normalize input to [-1, 1]
        float in[64];
        for (int j = 0; j < L; j++) in[j] = (xi[j] - 127.5f) / 127.5f;

        // Conv1D with padding=same (K=3, pad=1)
        for (int f = 0; f < F; f++) {
            for (int l = 0; l < L; l++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = l + kk - 1; // pad=1
                    float val = (idx >= 0 && idx < L) ? in[idx] : 0.0f;
                    sum += val * W_conv[f * K + kk];
                }
                conv_out[l * F + f] = sum;
            }
        }

        // ReLU + GlobalMaxPool
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int l = 0; l < L; l++) {
                float v = conv_out[l * F + f];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv > 0 ? maxv : 0;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * W_fc[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(conv_out);
    free(pool_out);
    free(logits);
    return 0;
}
```