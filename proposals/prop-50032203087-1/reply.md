```hypothesis
Family: label-cnn1d. A tiny 1D CNN (K=8 filters, kernel=3, ReLU, global max-pool, linear) exploits local temporal structure in the 64-sample quantized sinusoids. Anomalies (spikes, level shifts, frequency changes) create distinctive local patterns that a linear model misses. The model adds only ~1k parameters and ~2k FLOPs/item, so inference stays fast. If dev accuracy does not beat label-linear by ≥0.5 pp, the extra complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences (deterministic, numpy only).
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score → Conv1d(1→K, kernel=L, bias) → ReLU → GlobalMaxPool → Linear(K→C).
Hyperparameters (K, L, LR, epochs) chosen on last 20% of train.in (file order), then retrained on all train.
Weights format: magic 0x434E4E31, d, K, L, C; float32 mean[d], std[d], conv_w[K][L], conv_b[K], fc_w[K][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

# Hyperparameter grid for tuning split
GRID = [
    {"K": 8, "L": 3, "lr": 3e-3, "epochs": 50},
    {"K": 16, "L": 3, "lr": 3e-3, "epochs": 50},
    {"K": 8, "L": 5, "lr": 3e-3, "epochs": 50},
    {"K": 8, "L": 3, "lr": 1e-3, "epochs": 80},
]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def zscore(X, mean, std):
    return (X - mean) / (std + 1e-8)

def conv1d_forward(x, W, b):  # x: (B, d), W: (K, L), b: (K,) → (B, K, d-L+1)
    B, d = x.shape
    K, L = W.shape
    out_len = d - L + 1
    out = np.zeros((B, K, out_len), np.float32)
    for k in range(K):
        for p in range(out_len):
            out[:, k, p] = x[:, p:p+L] @ W[k] + b[k]
    return out

def conv1d_backward(grad_out, x, W):  # grad_out: (B, K, out_len) → grad_x (B, d), grad_W (K, L), grad_b (K,)
    B, d = x.shape
    K, L = W.shape
    out_len = d - L + 1
    grad_x = np.zeros((B, d), np.float32)
    grad_W = np.zeros((K, L), np.float32)
    grad_b = np.zeros(K, np.float32)
    for k in range(K):
        for p in range(out_len):
            g = grad_out[:, k, p]
            grad_b[k] += g.sum()
            grad_W[k] += (x[:, p:p+L].T @ g)
            grad_x[:, p:p+L] += g[:, None] * W[k]
    return grad_x, grad_W, grad_b

def train_cnn(X, y, K, L, lr, epochs, rng):
    n, d = X.shape
    C = 2
    # init
    W_conv = rng.uniform(-1, 1, (K, L)).astype(np.float32) * math.sqrt(6.0 / L)
    b_conv = np.zeros(K, np.float32)
    W_fc = rng.uniform(-1, 1, (K, C)).astype(np.float32) * math.sqrt(6.0 / K)
    b_fc = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x, yy = X[idx], y[idx]
            # forward
            conv_out = conv1d_forward(x, W_conv, b_conv)          # (B, K, out_len)
            relu_out = np.maximum(conv_out, 0)
            pooled = relu_out.max(axis=2)                          # (B, K)
            logits = pooled @ W_fc + b_fc                          # (B, C)
            # softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)     # (B, C)
            # backward
            grad_pooled = grad_logits @ W_fc.T                     # (B, K)
            grad_W_fc = pooled.T @ grad_logits + 1e-4 * W_fc
            grad_b_fc = grad_logits.sum(0)
            # through max-pool
            grad_relu = np.zeros_like(relu_out)
            max_pos = relu_out.argmax(axis=2)                      # (B, K)
            for b in range(len(yy)):
                for k in range(K):
                    grad_relu[b, k, max_pos[b, k]] = grad_pooled[b, k]
            # through ReLU
            grad_conv = grad_relu * (conv_out > 0)
            grad_x, grad_W_conv, grad_b_conv = conv1d_backward(grad_conv, x, W_conv)
            grad_W_conv += 1e-4 * W_conv
            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            # Adam update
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
    conv_out = conv1d_forward(X, W_conv, b_conv)
    relu_out = np.maximum(conv_out, 0)
    pooled = relu_out.max(axis=2)
    logits = pooled @ W_fc + b_fc
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # split: last 20% for tuning
    n = len(X)
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    # per-position z-score on training split
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_train_n = zscore(X_train.astype(np.float32), mean, std)
    X_val_n = zscore(X_val.astype(np.float32), mean, std)

    # grid search
    best_acc, best_cfg, best_params = -1, None, None
    for cfg in GRID:
        params = train_cnn(X_train_n, y_train, cfg["K"], cfg["L"], cfg["lr"], cfg["epochs"], rng)
        acc = evaluate(X_val_n, y_val, params)
        if acc > best_acc:
            best_acc, best_cfg, best_params = acc, cfg, params

    # retrain on full data
    X_full_n = zscore(X.astype(np.float32), mean, std)
    final_params = train_cnn(X_full_n, y, best_cfg["K"], best_cfg["L"], best_cfg["lr"], MAX_EPOCHS, rng)

    # save weights
    W_conv, b_conv, W_fc, b_fc = final_params
    K, L = W_conv.shape
    out = struct.pack("<5i", 0x434E4E31, d, K, L, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (C != 2 || d != 64 || K <= 0 || L <= 0 || L > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (d + d + (long)K * L + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)K * L;
    const float *W_fc = b_conv + K;
    const float *b_fc = W_fc + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *inorm = malloc(d * sizeof(float));
    float *conv_out = malloc((d - L + 1) * K * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) inorm[j] = (xi[j] - mean[j]) / std[j];
        // conv + ReLU
        int out_len = d - L + 1;
        for (int f = 0; f < K; f++) {
            const float *wf = W_conv + f * L;
            float bf = b_conv[f];
            float maxv = -1e30f;
            for (int p = 0; p < out_len; p++) {
                float sum = bf;
                for (int l = 0; l < L; l++) sum += inorm[p + l] * wf[l];
                float relu = sum > 0 ? sum : 0;
                if (relu > maxv) maxv = relu;
            }
            pooled[f] = maxv;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < K; f++) sum += pooled[f] * W_fc[f * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```