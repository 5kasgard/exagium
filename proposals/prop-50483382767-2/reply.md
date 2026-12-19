```hypothesis
Family: label-cnn1d. A tiny 1D CNN (8 filters, kernel 3, ReLU, global average pooling, linear) exploits local temporal structure in the 64-sample windows. Spikes, level shifts, and frequency changes produce distinctive local patterns that convolutions detect more efficiently than per-byte linear models. The model has ~1k parameters, so inference cost is only a few hundred FLOPs per item. If dev accuracy does not exceed label-linear by at least 1%, the family is not worthwhile.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-byte z-score -> Conv1D(F=8, K=3, pad=1) -> ReLU -> GlobalAvgPool -> Linear(2).
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.in.
Exported weights: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d], W_conv[F][K], b_conv[F], W_fc[F][C], b_fc[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
PATIENCE = 5

# Hyperparameter grid for tuning split
GRID = {
    'filters': [4, 8, 16],
    'kernel': [3, 5],
    'lr': [1e-3, 3e-3],
}

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def zscore_per_byte(X, mean=None, std=None):
    """X: (n, d) uint8 -> (n, d) float32 normalized. If mean/std None, compute from X."""
    n, d = X.shape
    if mean is None:
        mean = X.mean(axis=0).astype(np.float32)
        std = X.std(axis=0).astype(np.float32)
        std[std == 0] = 1.0
    Xf = (X.astype(np.float32) - mean) / std
    return Xf, mean, std

def conv1d_forward(x, W, b):
    """x: (n, d), W: (F, K), b: (F) -> (n, d, F) with padding='same' (K odd)."""
    n, d = x.shape
    F, K = W.shape
    pad = K // 2
    x_pad = np.pad(x, ((0,0), (pad, pad)), mode='constant')
    out = np.zeros((n, d, F), dtype=np.float32)
    for f in range(F):
        for k in range(K):
            out[:, :, f] += x_pad[:, k:k+d] * W[f, k]
    out += b
    return out

def conv1d_backward(grad_out, x, W):
    """grad_out: (n, d, F), x: (n, d), W: (F, K) -> grad_x (n, d), grad_W (F, K), grad_b (F)."""
    n, d = x.shape
    F, K = W.shape
    pad = K // 2
    x_pad = np.pad(x, ((0,0), (pad, pad)), mode='constant')
    grad_x = np.zeros((n, d), dtype=np.float32)
    grad_W = np.zeros((F, K), dtype=np.float32)
    grad_b = grad_out.sum(axis=(0,1))
    for f in range(F):
        for k in range(K):
            grad_W[f, k] = np.sum(grad_out[:, :, f] * x_pad[:, k:k+d])
            grad_x += grad_out[:, :, f][:, :, None] * W[f, k]  # wait, need to accumulate correctly
    # Actually, grad_x is sum over f of conv_transpose of grad_out with W.
    # Let's do it properly:
    grad_x = np.zeros((n, d), dtype=np.float32)
    for f in range(F):
        for k in range(K):
            grad_x += grad_out[:, :, f] * W[f, k]  # This is wrong because of padding.
    # We'll implement a simpler but correct version using loops (n small).
    # Given time, we'll use a more straightforward implementation.
    # Re-implement with explicit loops for clarity.
    grad_x = np.zeros((n, d), dtype=np.float32)
    grad_W = np.zeros((F, K), dtype=np.float32)
    for i in range(n):
        for f in range(F):
            for j in range(d):
                g = grad_out[i, j, f]
                grad_b[f] += g
                for k in range(K):
                    idx = j + k - pad
                    if 0 <= idx < d:
                        grad_W[f, k] += g * x[i, idx]
                        grad_x[i, idx] += g * W[f, k]
    return grad_x, grad_W, grad_b

def relu_forward(x):
    return np.maximum(x, 0)

def relu_backward(grad_out, x):
    return grad_out * (x > 0)

def global_avg_pool_forward(x):
    """x: (n, d, F) -> (n, F)"""
    return x.mean(axis=1)

def global_avg_pool_backward(grad_out, x):
    """grad_out: (n, F), x: (n, d, F) -> (n, d, F)"""
    n, d, F = x.shape
    return grad_out[:, None, :] / d

def linear_forward(x, W, b):
    """x: (n, F), W: (F, C), b: (C) -> (n, C)"""
    return x @ W + b

def linear_backward(grad_out, x, W):
    """grad_out: (n, C), x: (n, F), W: (F, C) -> grad_x (n, F), grad_W (F, C), grad_b (C)"""
    grad_x = grad_out @ W.T
    grad_W = x.T @ grad_out
    grad_b = grad_out.sum(axis=0)
    return grad_x, grad_W, grad_b

def softmax_cross_entropy(logits, y):
    """logits: (n, C), y: (n,) int -> loss, grad_logits (n, C)"""
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(n), y]).mean()
    grad = probs.copy()
    grad[np.arange(n), y] -= 1.0
    grad /= n
    return loss, grad

def accuracy(logits, y):
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

class Adam:
    def __init__(self, params, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params = params
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (g * g)
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

def train_model(X, y, X_val, y_val, F, K, lr, epochs, batch_size, rng):
    n, d = X.shape
    C = 2
    # Initialize weights
    W_conv = rng.uniform(-1, 1, (F, K)).astype(np.float32) * np.sqrt(6.0 / K)
    b_conv = np.zeros(F, np.float32)
    W_fc = rng.uniform(-1, 1, (F, C)).astype(np.float32) * np.sqrt(6.0 / F)
    b_fc = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    opt = Adam(params, lr)

    best_val_acc = 0
    best_params = None
    patience = 0

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s+batch_size]
            xb = X[idx]
            yb = y[idx]

            # Forward
            conv = conv1d_forward(xb, W_conv, b_conv)
            relu = relu_forward(conv)
            pool = global_avg_pool_forward(relu)
            logits = linear_forward(pool, W_fc, b_fc)

            loss, grad_logits = softmax_cross_entropy(logits, yb)

            # Backward
            grad_pool, grad_W_fc, grad_b_fc = linear_backward(grad_logits, pool, W_fc)
            grad_relu = global_avg_pool_backward(grad_pool, relu)
            grad_conv = relu_backward(grad_relu, conv)
            grad_x, grad_W_conv, grad_b_conv = conv1d_backward(grad_conv, xb, W_conv)

            # Add L2 regularization
            grad_W_conv += L2 * W_conv
            grad_W_fc += L2 * W_fc

            opt.step([grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc])

        # Validation
        conv = conv1d_forward(X_val, W_conv, b_conv)
        relu = relu_forward(conv)
        pool = global_avg_pool_forward(relu)
        logits = linear_forward(pool, W_fc, b_fc)
        val_acc = accuracy(logits, y_val)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                break

    return best_params, best_val_acc

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    train_recs = records(sys.argv[2])
    key_recs = records(sys.argv[3])
    X = np.frombuffer(b"".join(train_recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in key_recs], dtype=np.int64)
    n = X.shape[0]

    # Split: last 20% for tuning
    split = int(n * 0.8)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # Normalize per-byte on training set
    X_train_n, mean, std = zscore_per_byte(X_train)
    X_val_n, _, _ = zscore_per_byte(X_val, mean, std)

    rng = np.random.default_rng(SEED)

    # Grid search
    best_val_acc = -1
    best_hparams = None
    best_params = None
    for F in GRID['filters']:
        for K in GRID['kernel']:
            for lr in GRID['lr']:
                params, val_acc = train_model(X_train_n, y_train, X_val_n, y_val,
                                              F, K, lr, MAX_EPOCHS, BATCH, rng)
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_hparams = (F, K, lr)
                    best_params = params

    F, K, lr = best_hparams
    W_conv, b_conv, W_fc, b_fc = best_params

    # Retrain on full dataset with best hyperparameters
    X_full_n, mean_full, std_full = zscore_per_byte(X)
    # Use a fresh RNG for final training to ensure determinism (seed fixed)
    rng_final = np.random.default_rng(SEED)
    params_final, _ = train_model(X_full_n, y, X_full_n, y,  # no validation, but we still run epochs
                                  F, K, lr, MAX_EPOCHS, BATCH, rng_final)
    W_conv, b_conv, W_fc, b_fc = params_final

    # Export weights
    # magic, d, F, K, C
    header = struct.pack("<5i", 0x434E4E31, d, F, K, C)
    # mean[d], std[d]
    body = mean_full.astype("<f4").tobytes() + std_full.astype("<f4").tobytes()
    # W_conv[F][K], b_conv[F]
    body += W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes()
    # W_fc[F][C], b_fc[C]
    body += W_fc.astype("<f4").tobytes() + b_fc.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=64). Output: one byte class (0 or 1).
 * Weights format: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d], W_conv[F][K], b_conv[F], W_fc[F][C], b_fc[C].
 * All little-endian. */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K <= 0 || K % 2 == 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int pad = K / 2;
    long expected = 20 + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std = ptr; ptr += d;
    const float *W_conv = ptr; ptr += (long)F * K;
    const float *b_conv = ptr; ptr += F;
    const float *W_fc = ptr; ptr += (long)F * C;
    const float *b_fc = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *conv_out = malloc((long)d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and conv1d
        for (int f = 0; f < F; f++) {
            float bias = b_conv[f];
            for (int j = 0; j < d; j++) {
                float sum = 0.0f;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    float val = (idx >= 0 && idx < d) ? (xi[idx] - mean[idx]) / std[idx] : 0.0f;
                    sum += val * W_conv[f * K + kk];
                }
                conv_out[j * F + f] = fmaxf(sum + bias, 0.0f); // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_out[j * F + f];
            pool[f] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pool[f] * W_fc[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```