```hypothesis
The anomaly detection task involves local temporal patterns (spikes, level shifts, frequency changes) that a linear model on raw bytes cannot capture well. A small 1D CNN with a few filters can learn these patterns via local convolutions and global pooling, yielding higher accuracy while keeping inference cost low (a few thousand FLOPs per item). If dev accuracy does not exceed label-linear by at least 1%, the added complexity is not justified.
```

```python
"""1D CNN family for fixed-size byte label tasks.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, numpy only.
Architecture: per-position standardization -> Conv1D (F filters, kernel K, ReLU) -> global average pooling -> linear (2 classes).
Hyperparameters tuned on last 20% of train.in (file order), then retrained on all data.
Weights format: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d], conv_w[F][K], conv_b[F], lin_w[C][F], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
RNG = np.random.default_rng(SEED)

# Hyperparameter grid (small for speed)
GRID = {
    'F': [4, 8, 16],
    'K': [3, 5],
    'lr': [1e-3, 3e-3],
    'l2': [1e-4, 1e-3],
    'epochs': [50, 100],
    'batch': [32, 64],
}

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def standardize(X, mean, std):
    return (X - mean) / (std + 1e-8)

def conv1d_forward(X, W, b):  # X: (N, d), W: (F, K), b: (F,)
    N, d = X.shape
    F, K = W.shape
    out_len = d - K + 1
    out = np.zeros((N, F, out_len), dtype=np.float32)
    for f in range(F):
        for i in range(out_len):
            out[:, f, i] = b[f] + np.dot(X[:, i:i+K], W[f])
    return np.maximum(out, 0)  # ReLU

def softmax_cross_entropy_grad(logits, y):
    # logits: (N, C), y: (N,)
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)

def accuracy(logits, y):
    return np.mean(np.argmax(logits, axis=1) == y)

def train_cnn(X, y, val_X, val_y, F, K, lr, l2, epochs, batch):
    d = X.shape[1]
    C = 2
    # He init for conv
    W_conv = (RNG.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    # Xavier init for linear
    W_lin = (RNG.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    n = X.shape[0]
    best_val_acc = -1
    best_params = None

    for epoch in range(epochs):
        order = RNG.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb, yb = X[idx], y[idx]
            # forward
            conv_out = conv1d_forward(xb, W_conv, b_conv)  # (B, F, L)
            pool = conv_out.mean(axis=2)  # (B, F)
            logits = pool @ W_lin.T + b_lin  # (B, C)
            # backward
            grad_logits = softmax_cross_entropy_grad(logits, yb)  # (B, C)
            # linear grads
            grad_W_lin = grad_logits.T @ pool + l2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_lin  # (B, F)
            # conv grads (through ReLU and pooling)
            # pool = mean(conv_out, axis=2) -> grad_conv_out = grad_pool[:, :, None] / L
            L = conv_out.shape[2]
            grad_conv_out = grad_pool[:, :, None] / L  # (B, F, L)
            grad_conv_out[conv_out == 0] = 0  # ReLU
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(F):
                for k in range(K):
                    grad_W_conv[f, k] = np.sum(grad_conv_out[:, f, :] * xb[:, k:k+L]) + l2 * W_conv[f, k]
                grad_b_conv[f] = np.sum(grad_conv_out[:, f, :])
            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation accuracy
        val_conv = conv1d_forward(val_X, W_conv, b_conv)
        val_pool = val_conv.mean(axis=2)
        val_logits = val_pool @ W_lin.T + b_lin
        val_acc = accuracy(val_logits, val_y)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val_acc

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X_all.shape[1]
    C = card["classes"]
    # split: last 20% for tuning
    n = X_all.shape[0]
    split = int(0.8 * n)
    X_train, y_train = X_all[:split], y_all[:split]
    X_val, y_val = X_all[split:], y_all[split:]
    # per-position standardization on training set
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    X_train = standardize(X_train.astype(np.float32), mean, std)
    X_val = standardize(X_val.astype(np.float32), mean, std)

    best_cfg = None
    best_acc = -1
    best_weights = None
    for F in GRID['F']:
        for K in GRID['K']:
            for lr in GRID['lr']:
                for l2 in GRID['l2']:
                    for epochs in GRID['epochs']:
                        for batch in GRID['batch']:
                            params, val_acc = train_cnn(X_train, y_train, X_val, y_val, F, K, lr, l2, epochs, batch)
                            if val_acc > best_acc:
                                best_acc = val_acc
                                best_cfg = (F, K, lr, l2, epochs, batch)
                                best_weights = params
    print(f"Best config: F={best_cfg[0]}, K={best_cfg[1]}, lr={best_cfg[2]}, l2={best_cfg[3]}, epochs={best_cfg[4]}, batch={best_cfg[5]}, val_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on all data with best config
    F, K, lr, l2, epochs, batch = best_cfg
    X_all_std = standardize(X_all.astype(np.float32), mean, std)
    final_params, _ = train_cnn(X_all_std, y_all, X_val, y_val, F, K, lr, l2, epochs, batch)  # use val for early stopping? just train fixed epochs
    W_conv, b_conv, W_lin, b_lin = final_params

    # Save weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, F, K, C)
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
/* 1D CNN inference for label-cnn1d: ./infer weights.bin in.rec N
 * Input record: d bytes. Output record: one byte (class index 0 or 1).
 * Weights format: magic 0x434E4E31, int32 d, F, K, C; float32 mean[d], std[d], conv_w[F][K], conv_b[F], lin_w[C][F], lin_b[C]. */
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
    if (C != 2 || d <= 0 || F <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int L = d - K + 1;  // conv output length
    // pointer arithmetic
    float *ptr = (float *)(hd + 5);
    float *mean = ptr; ptr += d;
    float *std = ptr; ptr += d;
    float *conv_w = ptr; ptr += F * K;
    float *conv_b = ptr; ptr += F;
    float *lin_w = ptr; ptr += C * F;
    float *lin_b = ptr; ptr += C;
    // validate total size
    long expected = 20 + 4L * (2*d + F*K + F + C*F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_f = malloc(d * sizeof(float));
    float *conv_out = malloc(F * L * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // standardize
        for (int j = 0; j < d; j++) {
            in_f[j] = (xi[j] - mean[j]) / (std[j] + 1e-8f);
        }
        // conv1d + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = conv_w + f * K;
            float bf = conv_b[f];
            for (int p = 0; p < L; p++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) {
                    sum += in_f[p + kk] * wf[kk];
                }
                conv_out[f * L + p] = sum > 0.0f ? sum : 0.0f;
            }
        }
        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int p = 0; p < L; p++) sum += conv_out[f * L + p];
            pool[f] = sum / L;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * lin_w[c * F + f];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```