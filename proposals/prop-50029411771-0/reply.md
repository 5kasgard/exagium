```hypothesis
Family: label-cnn1d (1D convolutional net with weight sharing across time).
Why: Anomalies (spikes, level shifts, frequency changes) are translation-invariant patterns in the 64-step sinusoid windows; a small CNN with shared filters can detect them with fewer parameters than per-position embeddings, giving better accuracy or lower cost.
Failure: If dev accuracy does not exceed label-linear, or if inference instructions per item are higher, the hypothesis is falsified.
```

```python
"""label-cnn1d: 1D CNN with shared embeddings for fixed-byte anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: byte embedding (256, E) -> Conv1D (C_out filters, kernel K) -> ReLU -> global max pool -> Dense(2).
Hyperparameters (E, K, C_out) fixed; learning rate and epochs tuned on last 20% of train.in.
Deterministic (seed 1), single-thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed architecture
EMB_DIM = 2
KERNEL_SIZE = 3
OUT_CHANNELS = 4
SEED = 1

# Tuning grid
LR_GRID = [0.01, 0.003, 0.001]
EPOCH_GRID = [10, 20, 30]
BATCH = 64
L2 = 1e-4

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def conv1d_forward(x, W, b):
    # x: (N, L, E), W: (C_out, E, K), b: (C_out)
    N, L, E = x.shape
    C_out, _, K = W.shape
    L_out = L - K + 1
    # im2col
    x_col = np.lib.stride_tricks.as_strided(
        x, shape=(N, L_out, E, K),
        strides=(x.strides[0], x.strides[1], x.strides[2], x.strides[1])
    ).reshape(N, L_out, E * K)
    W_row = W.reshape(C_out, E * K).T  # (E*K, C_out)
    out = x_col @ W_row + b  # (N, L_out, C_out)
    return out

def conv1d_backward(dout, x, W):
    # dout: (N, L_out, C_out), x: (N, L, E), W: (C_out, E, K)
    N, L, E = x.shape
    C_out, _, K = W.shape
    L_out = L - K + 1
    x_col = np.lib.stride_tricks.as_strided(
        x, shape=(N, L_out, E, K),
        strides=(x.strides[0], x.strides[1], x.strides[2], x.strides[1])
    ).reshape(N, L_out, E * K)
    W_row = W.reshape(C_out, E * K)  # (C_out, E*K)
    # dW
    dW_row = x_col.transpose(0, 2, 1) @ dout  # (N, E*K, C_out) -> sum over N
    dW = dW_row.sum(axis=0).T.reshape(C_out, E, K)
    # db
    db = dout.sum(axis=(0, 1))
    # dx_col
    dx_col = dout @ W_row.T  # (N, L_out, E*K)
    dx_col = dx_col.reshape(N, L_out, E, K)
    # dx via stride trick accumulation
    dx = np.zeros_like(x)
    for k in range(K):
        dx[:, k:k+L_out, :] += dx_col[:, :, :, k]
    return dx, dW, db

def dense_forward(x, W, b):
    return x @ W + b

def dense_backward(dout, x, W):
    dW = x.T @ dout
    db = dout.sum(axis=0)
    dx = dout @ W.T
    return dx, dW, db

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    N = logits.shape[0]
    loss = -np.log(probs[np.arange(N), y]).mean()
    grad = probs.copy()
    grad[np.arange(N), y] -= 1.0
    grad /= N
    return loss, grad, probs

def accuracy(probs, y):
    return (probs.argmax(axis=1) == y).mean()

def train_model(X, y, lr, epochs, rng):
    N, L = X.shape
    C = 2
    # Parameters
    emb = rng.uniform(-0.1, 0.1, (256, EMB_DIM)).astype(np.float32)
    W1 = rng.uniform(-0.1, 0.1, (OUT_CHANNELS, EMB_DIM, KERNEL_SIZE)).astype(np.float32)
    b1 = np.zeros(OUT_CHANNELS, np.float32)
    W2 = rng.uniform(-0.1, 0.1, (OUT_CHANNELS, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for epoch in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]  # (B, L)
            yb = y[idx]
            # Forward
            # Embedding lookup
            x_emb = emb[xb]  # (B, L, E)
            # Conv
            conv_out = conv1d_forward(x_emb, W1, b1)
            relu_out = np.maximum(conv_out, 0)
            # Global max pool
            pool_out = relu_out.max(axis=1)  # (B, C_out)
            # Dense
            logits = dense_forward(pool_out, W2, b2)
            loss, grad_logits, probs = softmax_cross_entropy(logits, yb)
            # Backward
            grad_pool, dW2, db2 = dense_backward(grad_logits, pool_out, W2)
            # Max pool backward: only max positions get gradient
            max_mask = (relu_out == pool_out[:, None, :])
            grad_relu = max_mask * grad_pool[:, None, :]
            # ReLU backward
            grad_conv = grad_relu * (conv_out > 0)
            # Conv backward
            grad_x_emb, dW1, db1 = conv1d_backward(grad_conv, x_emb, W1)
            # Embedding backward
            demb = np.zeros_like(emb)
            np.add.at(demb, xb.reshape(-1), grad_x_emb.reshape(-1, EMB_DIM))
            # Gradients list
            grads = [demb, dW1, db1, dW2, db2]
            # L2 regularization
            for i, p in enumerate(params):
                grads[i] += L2 * p
            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return params

def evaluate(X, y, params):
    emb, W1, b1, W2, b2 = params
    x_emb = emb[X]
    conv_out = conv1d_forward(x_emb, W1, b1)
    relu_out = np.maximum(conv_out, 0)
    pool_out = relu_out.max(axis=1)
    logits = dense_forward(pool_out, W2, b2)
    _, _, probs = softmax_cross_entropy(logits, y)
    return accuracy(probs, y)

def main():
    card = json.load(open(sys.argv[1]))
    train_in = sys.argv[2]
    train_key = sys.argv[3]
    weights_out = sys.argv[4]

    X_all = np.frombuffer(b"".join(records(train_in)), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(train_key)], dtype=np.int64)
    n_all = len(X_all)
    # Split: last 20% for tuning
    split = n_all - n_all // 5
    X_train, y_train = X_all[:split], y_all[:split]
    X_tune, y_tune = X_all[split:], y_all[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_lr = LR_GRID[0]
    best_epochs = EPOCH_GRID[0]
    for lr in LR_GRID:
        for epochs in EPOCH_GRID:
            params = train_model(X_train, y_train, lr, epochs, np.random.default_rng(SEED))
            acc = evaluate(X_tune, y_tune, params)
            if acc > best_acc:
                best_acc = acc
                best_params = params
                best_lr = lr
                best_epochs = epochs
    # Retrain on all data with best hyperparameters
    final_params = train_model(X_all, y_all, best_lr, best_epochs, np.random.default_rng(SEED))

    # Save weights
    emb, W1, b1, W2, b2 = final_params
    # Magic: 0x434E4E31 (b'CNN1')
    magic = 0x434E4E31
    d = card["input"]["bytes"]
    C = card["classes"]
    E = EMB_DIM
    K = KERNEL_SIZE
    C_out = OUT_CHANNELS
    # Layout: magic, d, E, K, C_out, C
    header = struct.pack("<6i", magic, d, E, K, C_out, C)
    # Embedding: 256 * E floats
    emb_bytes = emb.astype("<f4").tobytes()
    # Conv weight: C_out * E * K floats
    w1_bytes = W1.astype("<f4").tobytes()
    b1_bytes = b1.astype("<f4").tobytes()
    # Dense weight: C_out * C floats
    w2_bytes = W2.astype("<f4").tobytes()
    b2_bytes = b2.astype("<f4").tobytes()
    out = header + emb_bytes + w1_bytes + b1_bytes + w2_bytes + b2_bytes
    open(weights_out, "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1). */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], C_out = hd[4], C = hd[5];
    if (d != 64 || E != 2 || K != 3 || C_out != 4 || C != 2) {
        fprintf(stderr, "unexpected architecture constants\n"); return 3;
    }
    long expected = 24
        + 4L * (256L * E)
        + 4L * (C_out * E * K)
        + 4L * C_out
        + 4L * (C_out * C)
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *emb = (const float *)(hd + 6);
    const float *W1 = emb + 256 * E;
    const float *b1 = W1 + C_out * E * K;
    const float *W2 = b1 + C_out;
    const float *b2 = W2 + C_out * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(C_out * (d - K + 1) * sizeof(float));
    float *pool_out = malloc(C_out * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Embedding lookup
        float x_emb[64][2];
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * E;
            x_emb[t][0] = e[0];
            x_emb[t][1] = e[1];
        }
        // Conv1D + ReLU
        int L_out = d - K + 1;
        for (int c = 0; c < C_out; c++) {
            const float *w = W1 + c * E * K;
            float bias = b1[c];
            for (int t = 0; t < L_out; t++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    sum += x_emb[t + kk][0] * w[kk * E + 0];
                    sum += x_emb[t + kk][1] * w[kk * E + 1];
                }
                conv_out[c * L_out + t] = sum > 0 ? sum : 0;
            }
        }
        // Global max pool
        for (int c = 0; c < C_out; c++) {
            float m = conv_out[c * L_out];
            for (int t = 1; t < L_out; t++) {
                float v = conv_out[c * L_out + t];
                if (v > m) m = v;
            }
            pool_out[c] = m;
        }
        // Dense
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < C_out; u++) {
                sum += pool_out[u] * W2[u * C + c];
            }
            logits[c] = sum;
        }
        // Argmax (first max wins)
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```