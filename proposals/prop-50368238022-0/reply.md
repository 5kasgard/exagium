```hypothesis
Family: label-tcn1 (one-layer temporal convolutional network).
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) that 1D convolutions capture well, while label-linear only uses per-position features. A small CNN with global max pooling adds translation invariance and interaction across time steps at minimal cost.
Failure sign: If dev accuracy does not exceed label-linear, the anomalies may not be local or the signal-to-noise ratio is too low for such a small model to learn useful filters.
```

```python
"""label-tcn1: one-layer 1D CNN with global max pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: input (64 bytes) -> normalize to [-1,1] -> conv1d(K filters, kernel=3, pad=1) -> ReLU -> global max pool -> linear(2) -> softmax.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.in.
Exported weights: magic 0x54434E31, d, C, K, kernel_size, padding, stride; float32 arrays in order:
conv_weight[K][kernel_size], conv_bias[K], fc_weight[C][K], fc_bias[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
# Hyperparameter grid for tuning split
K_CHOICES = [8, 16, 32]
LR_CHOICES = [1e-3, 3e-3]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X):
    # X: (N, 64) uint8 -> (N, 64) float32 in [-1, 1]
    return ((X.astype(np.float32) - 127.5) / 127.5)

def conv1d_forward(x, W, b):
    # x: (N, 1, 64), W: (K, 3), b: (K,) -> (N, K, 64)
    N, _, L = x.shape
    K = W.shape[0]
    out = np.zeros((N, K, L), dtype=np.float32)
    for n in range(N):
        for k in range(K):
            for i in range(L):
                val = b[k]
                for di in range(3):
                    idx = i - 1 + di
                    if 0 <= idx < L:
                        val += x[n, 0, idx] * W[k, di]
                out[n, k, i] = val
    return out

def relu(x):
    return np.maximum(x, 0)

def global_max_pool(x):
    # x: (N, K, L) -> (N, K)
    return x.max(axis=2)

def linear_forward(x, W, b):
    # x: (N, K), W: (C, K), b: (C,) -> (N, C)
    return x @ W.T + b

def softmax_cross_entropy_grad(logits, y):
    # logits: (N, C), y: (N,) int
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N

def train_model(X, y, K, lr, epochs, rng):
    N, L = X.shape
    C = 2
    # Initialize weights
    W_conv = (rng.uniform(-1, 1, (K, 3)) * math.sqrt(6.0 / 3)).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    W_fc = (rng.uniform(-1, 1, (C, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx].reshape(-1, 1, L)
            yy = y[idx]
            # Forward
            conv_out = conv1d_forward(x, W_conv, b_conv)
            h = relu(conv_out)
            pooled = global_max_pool(h)
            logits = linear_forward(pooled, W_fc, b_fc)
            # Loss gradient
            g_logits = softmax_cross_entropy_grad(logits, yy)
            # Backprop linear
            g_W_fc = g_logits.T @ pooled + L2 * W_fc
            g_b_fc = g_logits.sum(axis=0)
            g_pooled = g_logits @ W_fc
            # Backprop max pool
            g_h = np.zeros_like(h)
            for n in range(len(idx)):
                for k in range(K):
                    max_pos = np.argmax(h[n, k])
                    g_h[n, k, max_pos] = g_pooled[n, k]
            # Backprop ReLU
            g_conv = g_h * (conv_out > 0)
            # Backprop conv1d
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            for n in range(len(idx)):
                for k in range(K):
                    g_b_conv[k] += g_conv[n, k].sum()
                    for i in range(L):
                        for di in range(3):
                            idx_in = i - 1 + di
                            if 0 <= idx_in < L:
                                g_W_conv[k, di] += g_conv[n, k, i] * x[n, 0, idx_in]
            g_W_conv += L2 * W_conv
            grads = [g_W_conv, g_b_conv, g_W_fc, g_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def evaluate(X, y, params):
    W_conv, b_conv, W_fc, b_fc = params
    N, L = X.shape
    x = X.reshape(-1, 1, L)
    conv_out = conv1d_forward(x, W_conv, b_conv)
    h = relu(conv_out)
    pooled = global_max_pool(h)
    logits = linear_forward(pooled, W_fc, b_fc)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = len(y)
    # Split: last 20% for tuning
    split = int(0.8 * N)
    X_train, y_train = X_bytes[:split], y[:split]
    X_val, y_val = X_bytes[split:], y[split:]
    X_train_norm = normalize(X_train)
    X_val_norm = normalize(X_val)
    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_K = 16
    best_lr = LR
    # Grid search on tuning split
    for K in K_CHOICES:
        for lr in LR_CHOICES:
            params = train_model(X_train_norm, y_train, K, lr, min(MAX_EPOCHS, math.ceil(SAMPLES / len(y_train))), rng)
            acc = evaluate(X_val_norm, y_val, params)
            if acc > best_acc:
                best_acc = acc
                best_params = params
                best_K = K
                best_lr = lr
    # Retrain on all data with best hyperparameters
    X_all_norm = normalize(X_bytes)
    final_params = train_model(X_all_norm, y, best_K, best_lr, min(MAX_EPOCHS, math.ceil(SAMPLES / N)), rng)
    W_conv, b_conv, W_fc, b_fc = final_params
    K = best_K
    kernel_size = 3
    padding = 1
    stride = 1
    d = card["input"]["bytes"]
    C = card["classes"]
    # Pack weights
    magic = 0x54434E31  # TCN1
    header = struct.pack("<7i", magic, d, C, K, kernel_size, padding, stride)
    # All float32 little-endian
    body = (W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() +
            b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-tcn1 inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format: magic 0x54434E31, int32 d, C, K, kernel_size, padding, stride;
 * float32 conv_weight[K][kernel_size], conv_bias[K], fc_weight[C][K], fc_bias[C]. */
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
    if (nw < 28 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3], kernel_size = hd[4], padding = hd[5], stride = hd[6];
    if (d != 64 || C != 2 || kernel_size != 3 || padding != 1 || stride != 1 || K <= 0 || K > 256) {
        fprintf(stderr, "bad weights config\n"); return 3;
    }
    long expected_floats = (long)K * kernel_size + K + (long)C * K + C;
    if (nw != 28 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *conv_weight = (const float *)(hd + 7);
    const float *conv_bias = conv_weight + (long)K * kernel_size;
    const float *fc_weight = conv_bias + K;
    const float *fc_bias = fc_weight + (long)C * K;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *input = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * K * d);
    float *pooled = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize to [-1, 1]
        for (int j = 0; j < d; j++) input[j] = (xi[j] - 127.5f) / 127.5f;
        // Conv1D with padding=1, stride=1
        for (int f = 0; f < K; f++) {
            float max_val = -1e30f;
            for (int t = 0; t < d; t++) {
                float val = conv_bias[f];
                for (int di = 0; di < kernel_size; di++) {
                    int idx = t - padding + di;
                    if (idx >= 0 && idx < d) val += input[idx] * conv_weight[f * kernel_size + di];
                }
                conv_out[f * d + t] = val > 0 ? val : 0; // ReLU
                if (conv_out[f * d + t] > max_val) max_val = conv_out[f * d + t];
            }
            pooled[f] = max_val;
        }
        // Linear layer
        for (int c = 0; c < C; c++) {
            float val = fc_bias[c];
            for (int f = 0; f < K; f++) val += pooled[f] * fc_weight[c * K + f];
            logits[c] = val;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```