```hypothesis
Propose a tiny 1D CNN family "tinycnn" with per-byte normalization, 16 filters of size 3, ReLU, global max pooling, and a linear head. This architecture captures local anomalies (spikes, level shifts, frequency changes) in 64-sample windows with minimal parameters (~2k) and low inference cost. If dev accuracy does not exceed label-linear's 0.9695 or instructions/item exceed 10k, the approach fails.
```

```python
"""Tiny 1D CNN for anomaly detection: per-byte z-score, conv1d(16, kernel=3, pad=1), ReLU, global max pool, linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, uses validation split (last 20% of train.in) to pick epoch count."""
import json, math, struct, sys
import numpy as np

# Hyperparameters
SEED = 1
NUM_FILTERS = 16
KERNEL_SIZE = 3
LR = 1e-3
BATCH = 64
MAX_EPOCHS = 100
L2 = 1e-5
VAL_FRACTION = 0.2

rng = np.random.default_rng(SEED)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    return (X - mean) / std

def conv1d_forward(x, W, b):  # x: (B, L), W: (F, K), b: (F,) -> (B, L, F)
    B, L = x.shape
    F, K = W.shape
    pad = K // 2
    out = np.zeros((B, L, F), dtype=np.float32)
    for f in range(F):
        for i in range(L):
            s = 0.0
            for k in range(K):
                idx = i - pad + k
                if 0 <= idx < L:
                    s += x[:, idx] * W[f, k]
            out[:, i, f] = s + b[f]
    return out

def relu(x):
    return np.maximum(x, 0)

def global_max_pool(x):  # (B, L, F) -> (B, F)
    return np.max(x, axis=1)

def linear_forward(x, W, b):  # x: (B, F), W: (F, C), b: (C,) -> (B, C)
    return x @ W + b

def softmax_cross_entropy_grad(logits, y):  # logits: (B, C), y: (B,)
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B

def init_params(F, K, C):
    W_conv = rng.uniform(-1, 1, (F, K)).astype(np.float32) * math.sqrt(6.0 / K)
    b_conv = np.zeros(F, np.float32)
    W_fc = rng.uniform(-1, 1, (F, C)).astype(np.float32) * math.sqrt(6.0 / F)
    b_fc = np.zeros(C, np.float32)
    return [W_conv, b_conv, W_fc, b_fc]

def forward(X, params):
    W_conv, b_conv, W_fc, b_fc = params
    c = conv1d_forward(X, W_conv, b_conv)
    h = relu(c)
    p = global_max_pool(h)
    logits = linear_forward(p, W_fc, b_fc)
    return logits, (c, h, p)

def backward(X, y, params, cache):
    W_conv, b_conv, W_fc, b_fc = params
    c, h, p = cache
    B, L = X.shape
    F, K = W_conv.shape
    C = W_fc.shape[1]

    # grad on logits
    g_logits = softmax_cross_entropy_grad(linear_forward(p, W_fc, b_fc), y)

    # grad on linear
    g_W_fc = p.T @ g_logits + L2 * W_fc
    g_b_fc = g_logits.sum(axis=0)

    # grad on pool
    g_p = g_logits @ W_fc.T  # (B, F)

    # grad on relu (max pool backprop)
    g_h = np.zeros_like(h)
    for b in range(B):
        for f in range(F):
            max_idx = np.argmax(h[b, :, f])
            g_h[b, max_idx, f] = g_p[b, f]

    # grad on conv (ReLU derivative)
    g_c = g_h * (c > 0)

    # grad on conv weights and bias
    g_W_conv = np.zeros_like(W_conv)
    g_b_conv = np.zeros_like(b_conv)
    pad = K // 2
    for f in range(F):
        for k in range(K):
            idx_shift = k - pad
            if idx_shift < 0:
                x_slice = X[:, :L + idx_shift]
                g_slice = g_c[:, -idx_shift:, f]
            elif idx_shift > 0:
                x_slice = X[:, idx_shift:]
                g_slice = g_c[:, :-idx_shift, f]
            else:
                x_slice = X
                g_slice = g_c[:, :, f]
            g_W_conv[f, k] = np.sum(x_slice * g_slice) + L2 * W_conv[f, k]
        g_b_conv[f] = np.sum(g_c[:, :, f])

    return [g_W_conv, g_b_conv, g_W_fc, g_b_fc]

def adam_step(params, grads, state, t, lr=LR, beta1=0.9, beta2=0.999, eps=1e-8):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)
        state[i] = (m, v)

def accuracy(logits, y):
    return np.mean(np.argmax(logits, axis=1) == y)

def train_on_split(X, y, epochs, batch_size, params, state):
    n = X.shape[0]
    for ep in range(epochs):
        order = rng.permutation(n)
        t = ep * (n // batch_size + 1)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            Xb, yb = X[idx], y[idx]
            logits, cache = forward(Xb, params)
            grads = backward(Xb, yb, params, cache)
            t += 1
            adam_step(params, grads, state, t)

def evaluate(X, y, params):
    logits, _ = forward(X, params)
    return accuracy(logits, y)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    train_recs = records(sys.argv[2])
    key_recs = records(sys.argv[3])
    X = np.frombuffer(b"".join(train_recs), dtype=np.uint8).reshape(-1, d).astype(np.float32)
    y = np.array([r[0] for r in key_recs], dtype=np.int64)
    n_total = X.shape[0]
    n_val = int(n_total * VAL_FRACTION)
    n_train = n_total - n_val

    # Compute per-byte mean/std on full training set (no leakage, unsupervised)
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-8

    X_norm = normalize(X, mean, std)

    # Split
    X_train, X_val = X_norm[:n_train], X_norm[n_train:]
    y_train, y_val = y[:n_train], y[n_train:]

    # Search best epoch count on validation split
    best_val_acc = -1.0
    best_epoch = 1
    for ep in range(1, MAX_EPOCHS + 1):
        params = init_params(NUM_FILTERS, KERNEL_SIZE, C)
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        train_on_split(X_train, y_train, ep, BATCH, params, state)
        val_acc = evaluate(X_val, y_val, params)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = ep
    print(f"Best epoch: {best_epoch}, val acc: {best_val_acc:.4f}", file=sys.stderr)

    # Retrain on full data for best_epoch
    params = init_params(NUM_FILTERS, KERNEL_SIZE, C)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    train_on_split(X_norm, y, best_epoch, BATCH, params, state)

    # Pack weights
    W_conv, b_conv, W_fc, b_fc = params
    magic = 0x544E4E31  # "TNN1"
    header = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_fc.astype("<f4").tobytes() +
        b_fc.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* Tiny 1D CNN inference: ./infer weights.bin in.rec N */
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
    if (nw < 20 || hd[0] != 0x544E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 3 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    size_t expected = 20 + (size_t)d * 2 * 4 + (size_t)F * K * 4 + (size_t)F * 4 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (size_t)F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // convolution + bias
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - pad + kk;
                    if (idx >= 0 && idx < d) {
                        sum += x_norm[idx] * W_conv[f * K + kk];
                    }
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0; // ReLU fused
            }
        }

        // global max pooling
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * W_fc[f * C + c];
            }
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(wb); free(x); free(x_norm); free(conv_out); free(pool_out); free(logits);
    return 0;
}
```