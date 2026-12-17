```hypothesis
Family: label-conv1d – a tiny 1D convolutional network (one conv layer, ReLU, global average pooling, linear output).
Why: The input windows are 64-sample quantized sinusoids; anomalies are local disruptions (spikes, level shifts, frequency changes).
A small convolutional layer with a few filters can learn translation-invariant detectors for such local patterns, while a linear model on raw bytes cannot.
The model has ~100 parameters, so inference is extremely fast (a few thousand FLOPs per item).
Failure signal: If validation accuracy does not exceed label-linear by at least 0.5 % (absolute), the added complexity is not justified.
```

```python
"""label-conv1d: 1D convolutional network for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: input (d=64) -> z-score per position -> conv1d (kernel=3, padding=1, 16 filters) -> ReLU
-> global average pooling -> linear (2 classes). Hyperparameters (filters, kernel) chosen on last 20% of train.in."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
SAMPLES = 600000

# Hyperparameter search space
FILTER_OPTIONS = [8, 16]
KERNEL_OPTIONS = [3, 5]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def zscore_fit(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return mu, sd

def zscore_apply(X, mu, sd):
    return (X - mu) / sd

def softmax_cross_entropy_grad(logits, y):
    # logits: (N, C), y: (N,)
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)

def forward_conv1d(X, W, b):
    # X: (N, d), W: (F, K), b: (F,)
    N, d = X.shape
    F, K = W.shape
    pad = K // 2
    out = np.zeros((N, d, F), dtype=np.float32)
    for f in range(F):
        for i in range(d):
            total = b[f]
            for k in range(K):
                idx = i - pad + k
                if 0 <= idx < d:
                    total += X[:, idx] * W[f, k]
            out[:, i, f] = total
    return out  # (N, d, F)

def backward_conv1d(X, grad_out, W):
    # X: (N, d), grad_out: (N, d, F), W: (F, K)
    N, d = X.shape
    F, K = W.shape
    pad = K // 2
    grad_W = np.zeros_like(W)
    grad_b = np.zeros(F, dtype=np.float32)
    grad_X = np.zeros_like(X)
    for f in range(F):
        grad_b[f] = grad_out[:, :, f].sum()
        for k in range(K):
            w_grad = 0.0
            for i in range(d):
                idx = i - pad + k
                if 0 <= idx < d:
                    w_grad += np.dot(grad_out[:, i, f], X[:, idx])
                    grad_X[:, idx] += grad_out[:, i, f] * W[f, k]
            grad_W[f, k] = w_grad
    return grad_X, grad_W, grad_b

def train_model(X, y, mu, sd, d, C, num_filters, kernel_size, rng, val_data=None):
    # Initialize weights
    scale_w = math.sqrt(6.0 / (kernel_size))
    W = rng.uniform(-scale_w, scale_w, (num_filters, kernel_size)).astype(np.float32)
    b = np.zeros(num_filters, dtype=np.float32)
    scale_lin = math.sqrt(6.0 / num_filters)
    W_lin = rng.uniform(-scale_lin, scale_lin, (num_filters, C)).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    params = [W, b, W_lin, b_lin]
    adam_m = [np.zeros_like(p) for p in params]
    adam_v = [np.zeros_like(p) for p in params]
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]

            # Forward
            conv_out = forward_conv1d(xb, W, b)          # (B, d, F)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=1)               # (B, F)
            logits = pool_out @ W_lin + b_lin              # (B, C)

            # Loss gradient
            grad_logits = softmax_cross_entropy_grad(logits, yb)

            # Backward linear
            grad_W_lin = pool_out.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_lin.T              # (B, F)

            # Backward ReLU
            grad_relu = grad_pool[:, None, :] * (conv_out > 0)

            # Backward conv
            grad_x, grad_W, grad_b = backward_conv1d(xb, grad_relu, W)
            grad_W += L2 * W

            grads = [grad_W, grad_b, grad_W_lin, grad_b_lin]

            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                adam_m[i] = 0.9 * adam_m[i] + 0.1 * g
                adam_v[i] = 0.999 * adam_v[i] + 0.001 * g * g
                m_hat = adam_m[i] / (1 - 0.9 ** t)
                v_hat = adam_v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    return params

def evaluate(X, y, params):
    W, b, W_lin, b_lin = params
    conv_out = forward_conv1d(X, W, b)
    relu_out = np.maximum(conv_out, 0)
    pool_out = relu_out.mean(axis=1)
    logits = pool_out @ W_lin + b_lin
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    train_recs = records(sys.argv[2])
    key_recs = records(sys.argv[3])
    X = np.frombuffer(b"".join(train_recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in key_recs], dtype=np.int64)

    # Split: last 20% for validation
    n = X.shape[0]
    val_size = n // 5
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    # Fit z-score on training set only
    mu, sd = zscore_fit(X_train.astype(np.float64))
    X_train_z = zscore_apply(X_train.astype(np.float64), mu, sd).astype(np.float32)
    X_val_z = zscore_apply(X_val.astype(np.float64), mu, sd).astype(np.float32)

    rng = np.random.default_rng(SEED)

    best_acc = -1.0
    best_params = None
    best_hyper = None

    for num_filters in FILTER_OPTIONS:
        for kernel_size in KERNEL_OPTIONS:
            params = train_model(X_train_z, y_train, mu, sd, d, C, num_filters, kernel_size, rng)
            acc = evaluate(X_val_z, y_val, params)
            if acc > best_acc:
                best_acc = acc
                best_params = params
                best_hyper = (num_filters, kernel_size)

    # Retrain on full training set with best hyperparameters
    X_full_z = zscore_apply(X.astype(np.float64), mu, sd).astype(np.float32)
    num_filters, kernel_size = best_hyper
    final_params = train_model(X_full_z, y, mu, sd, d, C, num_filters, kernel_size, rng)

    W, b, W_lin, b_lin = final_params
    # Save weights.bin
    # Format: magic, d, kernel_size, num_filters, C, mean[d], std[d], W[F*K], b[F], W_lin[F*C], b_lin[C]
    magic = 0x434F4E56  # "CONV"
    out = struct.pack("<5i", magic, d, kernel_size, num_filters, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output record: one byte (class 0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 20L + 4L * (d + d + F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *W = sd + d;
    const float *b = W + (long)F * K;
    const float *W_lin = b + F;
    const float *b_lin = W_lin + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_z = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score
        for (int j = 0; j < d; j++) {
            x_z[j] = (xi[j] - mu[j]) / sd[j];
        }

        // conv1d + ReLU
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float sum = b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j - pad + kk;
                    if (idx >= 0 && idx < d) {
                        sum += x_z[idx] * W[(long)f * K + kk];
                    }
                }
                conv_out[(long)j * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) {
                sum += conv_out[(long)j * F + f];
            }
            pool_out[f] = sum / d;
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * W_lin[(long)f * C + c];
            }
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```