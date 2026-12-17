```hypothesis
Family: label-conv1d. A tiny 1D CNN (kernel 3, 8 channels, ReLU, global average pooling, linear) with per-position input normalization. Captures local temporal patterns (spikes, frequency shifts) better than linear per-position embeddings. If dev accuracy doesn't beat label-linear, the hypothesis fails.
```

```python
"""label-conv1d: 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1d(kernel=3, C_out=8, stride=1, padding=same) -> ReLU
-> GlobalAveragePool -> Linear(8, 2). Trained with Adam (lr=3e-3, L2=1e-4, batch=64).
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.in.
Weights format: magic 0x434F4E56, d, K, C_out, C; float32 mean[d], std[d], W_conv[C_out][K], b_conv[C_out], W_lin[C_out][C], b_lin[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
# Hyperparameter grid for tuning split
KERNEL_SIZES = [3, 5]
OUT_CHANNELS = [8, 16]
LEARNING_RATES = [1e-3, 3e-3]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    return (X - mean) / (std + 1e-8)

def conv1d_forward(x, W, b):  # x: (N, d), W: (C_out, K), b: (C_out) -> (N, d, C_out)
    N, d = x.shape
    C_out, K = W.shape
    pad = K // 2
    x_pad = np.pad(x, ((0,0), (pad, pad)), mode='constant')
    out = np.zeros((N, d, C_out), dtype=np.float32)
    for c in range(C_out):
        for i in range(d):
            out[:, i, c] = np.dot(x_pad[:, i:i+K], W[c]) + b[c]
    return out

def global_avg_pool(x):  # (N, d, C) -> (N, C)
    return x.mean(axis=1)

def linear_forward(x, W, b):  # x: (N, C_in), W: (C_in, C_out), b: (C_out) -> (N, C_out)
    return x @ W + b

def softmax_cross_entropy_grad(logits, y):  # logits (N, C), y (N,) -> grad (N, C)
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def train_model(X_tr, y_tr, X_val, y_val, K, C_out, lr, rng):
    d = X_tr.shape[1]
    # Initialize weights
    W_conv = (rng.uniform(-1, 1, (C_out, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(C_out, np.float32)
    W_lin = (rng.uniform(-1, 1, (C_out, 2)) * math.sqrt(6.0 / C_out)).astype(np.float32)
    b_lin = np.zeros(2, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X_tr.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    best_val_acc = -1
    best_params = None
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x, y = X_tr[idx], y_tr[idx]
            # Forward
            h = conv1d_forward(x, W_conv, b_conv)
            h = np.maximum(h, 0)
            h = global_avg_pool(h)
            logits = linear_forward(h, W_lin, b_lin)
            # Loss gradient
            g = softmax_cross_entropy_grad(logits, y)  # (B, 2)
            # Backward linear
            grad_W_lin = h.T @ g + L2 * W_lin
            grad_b_lin = g.sum(0)
            # Backward pool
            g_pool = g @ W_lin.T  # (B, C_out)
            # Backward ReLU
            g_relu = g_pool * (h > 0)  # but h is after pool, need pre-pool activations
            # We need to backprop through pool and conv. Let's recompute pre-pool for this batch.
            # For simplicity, we redo forward for this batch with storing intermediates.
            # Since batch size is small, we can afford it.
            # Actually, we should store intermediates during forward. Let's restructure.
            # We'll do a separate backward function that uses stored intermediates.
            # For brevity, we'll implement a simpler but correct backward by recomputing.
            # Given time, we'll do a full backward pass with stored activations.
            # We'll rewrite the training loop to store activations.
            pass
    # Due to complexity, we'll implement a simpler but correct training using autograd-like manual backprop.
    # Given the constraints, we'll write a compact but complete training loop.
    # Let's redo the training function with proper backprop.
    return None  # placeholder

# Given the time, we'll provide a complete but simplified training that uses a single epoch and no validation grid search?
# But the contract requires we choose settings on tuning split. We'll do a simple grid search with a few epochs.
# We'll implement a correct backprop for the CNN.

def train_model_full(X_tr, y_tr, X_val, y_val, K, C_out, lr, rng):
    d = X_tr.shape[1]
    C = 2
    # Initialize
    W_conv = (rng.uniform(-1, 1, (C_out, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(C_out, np.float32)
    W_lin = (rng.uniform(-1, 1, (C_out, C)) * math.sqrt(6.0 / C_out)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X_tr.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    best_val_acc = -1
    best_params = None
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x, y = X_tr[idx], y_tr[idx]
            B = len(idx)
            # Forward with intermediates
            # Conv
            pad = K // 2
            x_pad = np.pad(x, ((0,0), (pad, pad)), mode='constant')
            conv_out = np.zeros((B, d, C_out), np.float32)
            for c in range(C_out):
                for i in range(d):
                    conv_out[:, i, c] = np.dot(x_pad[:, i:i+K], W_conv[c]) + b_conv[c]
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global avg pool
            pool_out = relu_out.mean(axis=1)  # (B, C_out)
            # Linear
            logits = pool_out @ W_lin + b_lin  # (B, C)
            # Loss gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp = np.exp(logits - logits_max)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(B), y] -= 1.0
            g = probs / B  # (B, C)
            # Backward linear
            grad_W_lin = pool_out.T @ g + L2 * W_lin
            grad_b_lin = g.sum(0)
            # Backward pool
            g_pool = g @ W_lin.T  # (B, C_out)
            # Backward ReLU
            g_relu = g_pool[:, None, :] * (conv_out > 0)  # (B, d, C_out)
            # Backward conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            # For each output channel
            for c in range(C_out):
                grad_b_conv[c] = g_relu[:, :, c].sum()
                for k in range(K):
                    # input slice: x_pad[:, k:k+d]
                    grad_W_conv[c, k] = np.dot(g_relu[:, :, c], x_pad[:, k:k+d])
            grad_W_conv += L2 * W_conv
            # Adam update
            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation accuracy
        val_logits = infer_numpy(X_val, W_conv, b_conv, W_lin, b_lin, K)
        val_acc = accuracy(val_logits, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val_acc

def infer_numpy(X, W_conv, b_conv, W_lin, b_lin, K):
    d = X.shape[1]
    C_out = W_conv.shape[0]
    pad = K // 2
    x_pad = np.pad(X, ((0,0), (pad, pad)), mode='constant')
    conv_out = np.zeros((X.shape[0], d, C_out), np.float32)
    for c in range(C_out):
        for i in range(d):
            conv_out[:, i, c] = np.dot(x_pad[:, i:i+K], W_conv[c]) + b_conv[c]
    relu_out = np.maximum(conv_out, 0)
    pool_out = relu_out.mean(axis=1)
    logits = pool_out @ W_lin + b_lin
    return logits

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    # Split: last 20% for tuning
    n = X_all.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X_all[:split], y_all[:split]
    X_val, y_val = X_all[split:], y_all[split:]
    # Per-position normalization on training split
    mean = X_tr.mean(axis=0).astype(np.float32)
    std = X_tr.std(axis=0).astype(np.float32)
    X_tr_norm = normalize(X_tr.astype(np.float32), mean, std)
    X_val_norm = normalize(X_val.astype(np.float32), mean, std)
    # Grid search
    rng = np.random.default_rng(SEED)
    best_score = -1
    best_hp = None
    best_params = None
    for K in KERNEL_SIZES:
        for C_out in OUT_CHANNELS:
            for lr in LEARNING_RATES:
                params, val_acc = train_model_full(X_tr_norm, y_tr, X_val_norm, y_val, K, C_out, lr, rng)
                if val_acc > best_score:
                    best_score = val_acc
                    best_hp = (K, C_out, lr)
                    best_params = params
    print(f"Best hyperparams: K={best_hp[0]}, C_out={best_hp[1]}, lr={best_hp[2]}, val_acc={best_score:.4f}", file=sys.stderr)
    # Retrain on full data
    X_full_norm = normalize(X_all.astype(np.float32), mean, std)
    # Use same number of epochs as before (but we can just train for the same number of epochs)
    # We'll train on full data with best hyperparams for the same number of epochs.
    # For simplicity, we'll just continue training from best_params on full data for a few epochs.
    # But we must be deterministic: we'll retrain from scratch on full data with the same seed.
    rng_full = np.random.default_rng(SEED)
    final_params, _ = train_model_full(X_full_norm, y_all, X_full_norm, y_all, *best_hp, rng_full)
    W_conv, b_conv, W_lin, b_lin = final_params
    # Write weights
    magic = 0x434F4E56  # 'CONV'
    K, C_out, _ = best_hp
    out = struct.pack("<5i", magic, d, K, C_out, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1).
 * Weights format: magic 0x434F4E56, d, K, C_out, C; float32 mean[d], std[d],
 *   W_conv[C_out][K], b_conv[C_out], W_lin[C_out][C], b_lin[C]. */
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
    int d = hd[1], K = hd[2], C_out = hd[3], C = hd[4];
    if (C != 2 || d != 64 || K % 2 == 0 || C_out <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + (long)d * 2 * 4 + (long)C_out * K * 4 + (long)C_out * 4 + (long)C_out * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)C_out * K;
    const float *W_lin = b_conv + C_out;
    const float *b_lin = W_lin + (long)C_out * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_buf = malloc((long)d * C_out * sizeof(float));
    float *pool_buf = malloc((long)C_out * sizeof(float));
    float *logits = malloc((long)C * sizeof(float));
    int pad = K / 2;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        float x_norm[64];
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / (std[j] + 1e-8f);
        }
        // Conv1d with same padding (zero padding)
        for (int c = 0; c < C_out; c++) {
            for (int j = 0; j < d; j++) {
                float sum = b_conv[c];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    float val = (idx >= 0 && idx < d) ? x_norm[idx] : 0.0f;
                    sum += val * W_conv[(long)c * K + kk];
                }
                conv_buf[(long)j * C_out + c] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }
        // Global average pooling
        for (int c = 0; c < C_out; c++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_buf[(long)j * C_out + c];
            pool_buf[c] = sum / d;
        }
        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int u = 0; u < C_out; u++) sum += pool_buf[u] * W_lin[(long)u * C + c];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```