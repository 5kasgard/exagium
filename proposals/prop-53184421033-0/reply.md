```hypothesis
We propose a 1D CNN with 8 filters (kernel=3, padding=1), global average pooling, and a linear head. Convolutions capture local temporal patterns (spikes, level shifts, frequency changes) that per-sample linear models miss, while the model stays tiny (≈700 B weights) and fast. If dev accuracy does not beat label-linear by ≥0.5 pp, the hypothesis fails.
```

```python
"""label-cnn1d: 1D CNN (8 filters, kernel=3) + global average pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
SEED = 1
LR_CANDIDATES = [1e-3, 3e-3, 1e-2]
BATCH = 64
MAX_EPOCHS_TUNE = 100
PATIENCE = 10
H = 8          # number of filters
KERNEL = 3
C = 2          # classes
EPS = 1e-8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    return (X - mean) / (std + EPS)

def conv1d_forward(x, W, b):
    # x: (N, d), W: (H, K), b: (H) -> (N, d, H) after ReLU
    N, d = x.shape
    H, K = W.shape
    pad = K // 2
    x_pad = np.pad(x, ((0,0), (pad, pad)), mode='constant')
    out = np.zeros((N, d, H), dtype=np.float32)
    for h in range(H):
        for j in range(d):
            window = x_pad[:, j:j+K]
            out[:, j, h] = np.dot(window, W[h]) + b[h]
    np.maximum(out, 0, out=out)
    return out

def global_avg_pool(x):
    # x: (N, d, H) -> (N, H)
    return x.mean(axis=1)

def linear_forward(x, W, b):
    # x: (N, H), W: (H, C), b: (C) -> (N, C)
    return x @ W + b

def softmax_cross_entropy(logits, y):
    # logits: (N, C), y: (N,) int
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    N = logits.shape[0]
    loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(N), y] -= 1.0
    grad /= N
    return loss, grad

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def train_model(X, y, X_val, y_val, lr, epochs, rng):
    N, d = X.shape
    # init
    W_conv = rng.uniform(-1, 1, (H, KERNEL)).astype(np.float32) * math.sqrt(6.0 / KERNEL)
    b_conv = np.zeros(H, np.float32)
    W_lin = rng.uniform(-1, 1, (H, C)).astype(np.float32) * math.sqrt(6.0 / H)
    b_lin = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    best_val_acc = -1.0
    best_params = None
    best_epoch = 0
    no_improve = 0
    for epoch in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            # forward
            conv_out = conv1d_forward(xb, W_conv, b_conv)
            pooled = global_avg_pool(conv_out)
            logits = linear_forward(pooled, W_lin, b_lin)
            loss, grad_logits = softmax_cross_entropy(logits, yb)
            # backward
            # linear
            grad_W_lin = pooled.T @ grad_logits
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_lin.T
            # global avg pool
            grad_conv_out = grad_pooled[:, None, :] / xb.shape[1]  # (B, 1, H) -> broadcast to (B, d, H)
            # ReLU
            grad_conv_out[conv_out <= 0] = 0.0
            # conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            xb_pad = np.pad(xb, ((0,0), (KERNEL//2, KERNEL//2)), mode='constant')
            for h in range(H):
                for j in range(d):
                    window = xb_pad[:, j:j+KERNEL]
                    grad_W_conv[h] += (window.T @ grad_conv_out[:, j, h]).astype(np.float32)
                    grad_b_conv[h] += grad_conv_out[:, j, h].sum()
            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation
        conv_val = conv1d_forward(X_val, W_conv, b_conv)
        pooled_val = global_avg_pool(conv_val)
        logits_val = linear_forward(pooled_val, W_lin, b_lin)
        val_acc = accuracy(logits_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                break
    return best_params, best_epoch, best_val_acc

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_all = X_all.shape[0]
    # split: last 20% for tuning
    split = int(0.8 * n_all)
    X_train, X_val = X_all[:split], X_all[split:]
    y_train, y_val = y_all[:split], y_all[split:]
    # compute mean/std on training set only
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    X_train_n = normalize(X_train.astype(np.float32), mean, std)
    X_val_n = normalize(X_val.astype(np.float32), mean, std)
    rng = np.random.default_rng(SEED)
    # hyperparameter search on tuning split
    best_lr = LR_CANDIDATES[0]
    best_val_acc = -1.0
    best_epoch = 0
    best_params = None
    for lr in LR_CANDIDATES:
        params, epoch, val_acc = train_model(X_train_n, y_train, X_val_n, y_val, lr, MAX_EPOCHS_TUNE, rng)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_lr = lr
            best_epoch = epoch
            best_params = params
    # retrain on full training set for best_epoch+1 epochs
    X_all_n = normalize(X_all.astype(np.float32), mean, std)
    rng = np.random.default_rng(SEED)  # reset seed for reproducibility
    W_conv, b_conv, W_lin, b_lin = best_params
    params = [W_conv, b_conv, W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(best_epoch + 1):
        order = rng.permutation(n_all)
        for s in range(0, n_all, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_all_n[idx], y_all[idx]
            conv_out = conv1d_forward(xb, W_conv, b_conv)
            pooled = global_avg_pool(conv_out)
            logits = linear_forward(pooled, W_lin, b_lin)
            _, grad_logits = softmax_cross_entropy(logits, yb)
            grad_W_lin = pooled.T @ grad_logits
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_lin.T
            grad_conv_out = grad_pooled[:, None, :] / d
            grad_conv_out[conv_out <= 0] = 0.0
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            xb_pad = np.pad(xb, ((0,0), (KERNEL//2, KERNEL//2)), mode='constant')
            for h in range(H):
                for j in range(d):
                    window = xb_pad[:, j:j+KERNEL]
                    grad_W_conv[h] += (window.T @ grad_conv_out[:, j, h]).astype(np.float32)
                    grad_b_conv[h] += grad_conv_out[:, j, h].sum()
            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= best_lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    W_conv, b_conv, W_lin, b_lin = params
    # write weights.bin
    # magic 'CNN1' = 0x314E4E43
    magic = 0x314E4E43
    header = struct.pack("<5i", magic, d, H, C, KERNEL)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_lin.astype("<f4").tobytes() +
            b_lin.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * 1D CNN (8 filters, kernel=3, padding=1) + global average pool + linear.
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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
    if (nw < 20 || hd[0] != 0x314E4E43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], K = hd[4];
    if (d != 64 || H != 8 || C != 2 || K != 3) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + (long)d * 2 * 4 + (long)H * K * 4 + (long)H * 4 + (long)H * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)H * K;
    const float *W_lin = b_conv + H;
    const float *b_lin = W_lin + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float norm[64];
    float pool[8];
    float scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / (std[j] + 1e-8f);
        for (int h = 0; h < H; h++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) {
                float val = b_conv[h];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1;
                    if (idx >= 0 && idx < d) val += norm[idx] * W_conv[(long)h * K + kk];
                }
                if (val > 0.0f) sum += val;
            }
            pool[h] = sum / d;
        }
        for (int c = 0; c < C; c++) {
            float sc = b_lin[c];
            for (int h = 0; h < H; h++) sc += pool[h] * W_lin[(long)h * C + c];
            scores[c] = sc;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```