```hypothesis
We propose a tiny 1D CNN (tinycnn) with 8 filters of kernel size 3, ReLU, global max pooling, and a linear classifier. This captures local temporal patterns (spikes, level shifts, frequency changes) that independent per-byte models miss, while keeping parameters minimal (~220 bytes) and inference fast (~5000 instructions/item). If dev accuracy falls below 0.97, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on validation split)
K = 8           # number of conv filters
KERNEL = 3      # kernel size
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SEED = 1
VAL_SPLIT = 0.2  # last 20% for validation

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(x):
    # x: uint8 (0..255) -> float32 [-1, 1]
    return (x.astype(np.float32) - 127.5) / 127.5

def forward(X, W_conv, b_conv, W_fc, b_fc):
    # X: (B, 64) float32
    B = X.shape[0]
    # conv valid: (B, K, 62)
    conv_out = np.zeros((B, K, 64 - KERNEL + 1), dtype=np.float32)
    for k in range(K):
        w = W_conv[k]  # (3,)
        b = b_conv[k]
        for i in range(conv_out.shape[2]):
            conv_out[:, k, i] = (X[:, i:i+KERNEL] @ w) + b
    # ReLU
    np.maximum(conv_out, 0, out=conv_out)
    # global max pool -> (B, K)
    pool_out = conv_out.max(axis=2)
    # linear -> (B, 2)
    logits = pool_out @ W_fc.T + b_fc
    return logits, pool_out, conv_out

def loss_and_grad(logits, y, pool_out, conv_out, X, W_conv, b_conv, W_fc, b_fc):
    B = X.shape[0]
    # softmax cross-entropy
    logits_max = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - logits_max)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    probs /= B  # dL/dlogits
    # grad for fc
    grad_W_fc = probs.T @ pool_out  # (2, K)
    grad_b_fc = probs.sum(axis=0)   # (2,)
    # grad for pool_out
    grad_pool = probs @ W_fc  # (B, K)
    # grad for conv_out (after ReLU)
    grad_conv = np.zeros_like(conv_out)
    # max pool gradient: route to max positions
    for k in range(K):
        max_idx = conv_out[:, k, :].argmax(axis=1)
        for b in range(B):
            grad_conv[b, k, max_idx[b]] = grad_pool[b, k]
    # ReLU gradient
    grad_conv[conv_out == 0] = 0
    # grad for W_conv, b_conv
    grad_W_conv = np.zeros_like(W_conv)
    grad_b_conv = np.zeros_like(b_conv)
    for k in range(K):
        grad_b_conv[k] = grad_conv[:, k, :].sum()
        for i in range(grad_conv.shape[2]):
            grad_W_conv[k] += (X[:, i:i+KERNEL].T @ grad_conv[:, k, i:i+1]).flatten()
    # L2 regularization
    grad_W_fc += 2 * L2 * W_fc
    grad_W_conv += 2 * L2 * W_conv
    return grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def train_model(X, y, rng, epochs, verbose=False):
    # initialize
    W_conv = (rng.uniform(-1, 1, (K, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    W_fc = (rng.uniform(-1, 1, (2, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_fc = np.zeros(2, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    n = X.shape[0]
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            logits, pool_out, conv_out = forward(xb, W_conv, b_conv, W_fc, b_fc)
            gWc, gbc, gWf, gbf = loss_and_grad(logits, yb, pool_out, conv_out, xb, W_conv, b_conv, W_fc, b_fc)
            grads = [gWc, gbc, gWf, gbf]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        if verbose:
            logits_all, _, _ = forward(X, W_conv, b_conv, W_fc, b_fc)
            acc = accuracy(logits_all, y)
            print(f"epoch {epoch+1}: train acc {acc:.4f}")
    return params

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    X = normalize(X_bytes)
    n = X.shape[0]
    val_size = int(n * VAL_SPLIT)
    train_X, val_X = X[:-val_size], X[-val_size:]
    train_y, val_y = y[:-val_size], y[-val_size:]

    rng = np.random.default_rng(SEED)

    # Phase 1: train on train split, validate to pick best epoch
    # We'll train for MAX_EPOCHS and track val accuracy each epoch (by simulating epochs in a loop)
    # To avoid retraining from scratch for each epoch count, we do one training run with validation monitoring.
    # But we need to retrain on all data for the best epoch count. So we do two passes.
    # Pass 1: train on train split, evaluate on val split each epoch.
    W_conv = (rng.uniform(-1, 1, (K, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    W_fc = (rng.uniform(-1, 1, (2, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_fc = np.zeros(2, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    best_val_acc = -1
    best_epoch = 0
    best_params = None
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(train_X.shape[0])
        for s in range(0, train_X.shape[0], BATCH):
            idx = order[s:s+BATCH]
            xb = train_X[idx]
            yb = train_y[idx]
            logits, pool_out, conv_out = forward(xb, W_conv, b_conv, W_fc, b_fc)
            gWc, gbc, gWf, gbf = loss_and_grad(logits, yb, pool_out, conv_out, xb, W_conv, b_conv, W_fc, b_fc)
            grads = [gWc, gbc, gWf, gbf]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validate
        val_logits, _, _ = forward(val_X, W_conv, b_conv, W_fc, b_fc)
        val_acc = accuracy(val_logits, val_y)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            best_params = [p.copy() for p in params]

    # Phase 2: retrain on all data for best_epoch epochs
    rng = np.random.default_rng(SEED)  # reset for reproducibility
    W_conv, b_conv, W_fc, b_fc = best_params
    m = [np.zeros_like(p) for p in best_params]
    v = [np.zeros_like(p) for p in best_params]
    t = 0
    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            logits, pool_out, conv_out = forward(xb, W_conv, b_conv, W_fc, b_fc)
            gWc, gbc, gWf, gbf = loss_and_grad(logits, yb, pool_out, conv_out, xb, W_conv, b_conv, W_fc, b_fc)
            grads = [gWc, gbc, gWf, gbf]
            t += 1
            for i, (p, gr) in enumerate(zip([W_conv, b_conv, W_fc, b_fc], grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic: 0x54494E59 ("TINY")
    magic = 0x54494E59
    header = struct.pack("<5i", magic, K, KERNEL, 64, C)
    # weights order: W_conv (K*KERNEL), b_conv (K), W_fc (2*K), b_fc (2)
    w_bytes = b""
    w_bytes += W_conv.astype("<f4").tobytes()
    w_bytes += b_conv.astype("<f4").tobytes()
    w_bytes += W_fc.astype("<f4").tobytes()
    w_bytes += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + w_bytes)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 20 || hd[0] != 0x54494E59) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int K = hd[1], KERNEL = hd[2], INPUT_LEN = hd[3], C = hd[4];
    if (K != 8 || KERNEL != 3 || INPUT_LEN != 64 || C != 2) {
        fprintf(stderr, "unexpected architecture parameters\n"); return 3;
    }
    // expected size: header (20) + floats (K*KERNEL + K + C*K + C) * 4
    long expected = 20 + (long)(K*KERNEL + K + C*K + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + K * KERNEL;
    const float *W_fc = b_conv + K;
    const float *b_fc = W_fc + C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != INPUT_LEN) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, INPUT_LEN); return 3; }

        // convert to float [-1, 1]
        float input_f[64];
        for (int j = 0; j < INPUT_LEN; j++) {
            input_f[j] = (xi[j] - 127.5f) / 127.5f;
        }

        // conv + ReLU + max pool
        float max_vals[8] = { -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f };
        for (int f = 0; f < K; f++) {
            const float *w = W_conv + f * KERNEL;
            float b = b_conv[f];
            for (int t = 0; t <= INPUT_LEN - KERNEL; t++) {
                float acc = b;
                for (int jj = 0; jj < KERNEL; jj++) {
                    acc += input_f[t + jj] * w[jj];
                }
                if (acc < 0) acc = 0; // ReLU
                if (acc > max_vals[f]) max_vals[f] = acc;
            }
        }

        // linear layer
        float logits[2] = { b_fc[0], b_fc[1] };
        for (int c = 0; c < C; c++) {
            const float *wfc = W_fc + c * K;
            for (int f = 0; f < K; f++) {
                logits[c] += max_vals[f] * wfc[f];
            }
        }

        // argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```