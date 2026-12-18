```hypothesis
Family: label-conv1d – a tiny 1D convolutional network (8 filters, kernel 3, global average pooling, linear output).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) in 64-sample sinusoids; weight-sharing convolutions capture such patterns more efficiently than per-position dense tables.
Failure signal: If dev accuracy does not exceed label-linear (≈0.95) or inference cost exceeds 2× label-linear, the family is not justified.
```

```python
"""label-conv1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: input (64) -> conv1d (F filters, kernel K, padding same) -> ReLU -> global avg pool -> linear (2).
Hyperparameters chosen on last 20% of train.in (validation), then retrained on all train."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid for validation
GRID = {
    'F': [4, 8, 16],
    'K': [3, 5],
    'lr': [1e-3, 3e-3],
}
SEED = 1
EPOCHS_GRID = 10
EPOCHS_FULL = 50
BATCH = 64
L2 = 1e-4

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X):
    # X: (N, 64) uint8 -> float32 [-1, 1]
    return (X.astype(np.float32) - 127.5) / 127.5

def im2col(x, K):
    # x: (64,) -> (64, K) with zero padding (same)
    pad = (K - 1) // 2
    xp = np.pad(x, (pad, pad), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(xp, K)
    return cols  # (64, K)

def forward_conv(x, W, b):
    # x: (N, 64), W: (F, K), b: (F)
    N = x.shape[0]
    F, K = W.shape
    pad = (K - 1) // 2
    xp = np.pad(x, ((0,0),(pad,pad)), mode='constant')
    # im2col: (N, 64, K)
    cols = np.lib.stride_tricks.sliding_window_view(xp, K, axis=1)
    # (N, 64, K) @ (K, F) -> (N, 64, F)
    out = np.matmul(cols, W.T) + b  # broadcasting
    return out  # (N, 64, F)

def loss_and_grad(X, y, W_conv, b_conv, W_lin, b_lin):
    N = X.shape[0]
    # conv + ReLU
    conv_out = forward_conv(X, W_conv, b_conv)  # (N, 64, F)
    relu_out = np.maximum(conv_out, 0)
    # global average pooling
    pooled = relu_out.mean(axis=1)  # (N, F)
    # linear
    logits = pooled @ W_lin.T + b_lin  # (N, 2)
    # softmax + cross-entropy
    logits_max = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - logits_max)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(N), y]).mean()
    # L2 regularization
    loss += L2 * (np.sum(W_conv**2) + np.sum(W_lin**2))
    # gradients
    dlogits = probs
    dlogits[np.arange(N), y] -= 1
    dlogits /= N
    # linear grads
    dW_lin = dlogits.T @ pooled + 2 * L2 * W_lin
    db_lin = dlogits.sum(axis=0)
    # pooled grads
    dpooled = dlogits @ W_lin  # (N, F)
    # pooling grads: divide by 64
    drelu = dpooled[:, None, :] / 64.0  # (N, 1, F) -> broadcast to (N, 64, F)
    # ReLU grads
    dconv = drelu * (conv_out > 0)
    # conv grads
    # dW_conv: (F, K) = sum over N, 64 of dconv[n, t, f] * x_window[n, t, :]
    # We'll use im2col again
    pad = (W_conv.shape[1] - 1) // 2
    xp = np.pad(X, ((0,0),(pad,pad)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(xp, W_conv.shape[1], axis=1)  # (N, 64, K)
    # dW_conv[f, k] = sum_{n,t} dconv[n, t, f] * cols[n, t, k]
    dW_conv = np.einsum('ntf,ntk->fk', dconv, cols) + 2 * L2 * W_conv
    db_conv = dconv.sum(axis=(0,1))
    return loss, (dW_conv, db_conv, dW_lin, db_lin)

def train_model(X_tr, y_tr, X_val, y_val, F, K, lr, epochs, rng):
    # Initialize weights
    W_conv = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_lin = rng.normal(0, math.sqrt(2.0 / F), size=(2, F)).astype(np.float32)
    b_lin = np.zeros(2, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    n = X_tr.shape[0]
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            loss, grads = loss_and_grad(xb, yb, *params)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    # Validation accuracy
    conv_out = forward_conv(X_val, W_conv, b_conv)
    relu_out = np.maximum(conv_out, 0)
    pooled = relu_out.mean(axis=1)
    logits = pooled @ W_lin.T + b_lin
    preds = logits.argmax(axis=1)
    acc = (preds == y_val).mean()
    return acc, params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    N = X.shape[0]
    assert N == 4000
    # Split: first 80% train, last 20% validation
    split = 3200
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    X_tr = normalize(X_tr)
    X_val = normalize(X_val)

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_cfg = None

    # Grid search
    for F in GRID['F']:
        for K in GRID['K']:
            for lr in GRID['lr']:
                rng_cfg = np.random.default_rng(SEED + F*100 + K*10 + int(lr*10000))
                acc, params = train_model(X_tr, y_tr, X_val, y_val, F, K, lr, EPOCHS_GRID, rng_cfg)
                if acc > best_acc:
                    best_acc = acc
                    best_params = params
                    best_cfg = (F, K, lr)
                    print(f"New best: F={F}, K={K}, lr={lr}, val_acc={acc:.4f}")

    # Retrain on full data with best config
    F, K, lr = best_cfg
    print(f"Retraining on full data with F={F}, K={K}, lr={lr}")
    X_full = normalize(X)
    rng_full = np.random.default_rng(SEED)
    _, final_params = train_model(X_full, y, X_full, y, F, K, lr, EPOCHS_FULL, rng_full)
    W_conv, b_conv, W_lin, b_lin = final_params

    # Save weights
    # Magic: 0x434E5631 ("CNV1"), d=64, F, K, C=2
    # Order: W_conv (F*K), b_conv (F), W_lin (2*F), b_lin (2) all float32 little-endian
    magic = 0x434E5631
    d = 64
    out = struct.pack("<5i", magic, d, F, K, C)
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
 * Each input record is 64 bytes; output is one byte (class 0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K <= 0 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20
        + (size_t)F * K * sizeof(float)
        + (size_t)F * sizeof(float)
        + (size_t)C * F * sizeof(float)
        + (size_t)C * sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expected %zu\n", nw, expected); return 3; }

    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + (size_t)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (size_t)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * 64 * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input to [-1, 1]
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (xi[j] - 127.5f) / 127.5f;

        // Conv1D with padding='same'
        int pad = (K - 1) / 2;
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < 64; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    float val = (idx >= 0 && idx < 64) ? xf[idx] : 0.0f;
                    sum += val * W_conv[f * K + kk];
                }
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < 64; t++) sum += conv_out[t * F + f];
            pooled[f] = sum / 64.0f;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_lin[c * F + f];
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