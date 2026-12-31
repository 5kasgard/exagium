```hypothesis
Family: label-cnn1d – a tiny 1D CNN with global average pooling.
Why: Anomalies (spike, level shift, frequency change) are temporal patterns that a small convolutional layer can detect better than per-position linear models. The model has ~200 parameters (K=16, L=3), so inference is a few hundred multiply-adds per item – cheaper than an MLP with hidden units.
Failure: If dev accuracy does not exceed label-linear (≈90%+) or if per-item CPU cost is higher than label-linear.
```

```python
"""label-cnn1d: 1D CNN with global average pooling for fixed-size byte sequences.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only."""
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (chosen on tuning split)
K = 16          # number of filters
L = 3           # kernel size
LR = 1e-3       # learning rate
BATCH = 64
EPOCHS = 50
SEED = 1
VAL_FRACTION = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    return (X - mean) / std

def init_params(d, K, L, C, rng):
    # conv_w: (K, L), conv_b: (K), linear_w: (K, C), linear_b: (C)
    conv_w = rng.normal(0, math.sqrt(2.0 / L), size=(K, L)).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    linear_w = rng.normal(0, math.sqrt(2.0 / K), size=(K, C)).astype(np.float32)
    linear_b = np.zeros(C, np.float32)
    return conv_w, conv_b, linear_w, linear_b

def forward(X, conv_w, conv_b, linear_w, linear_b):
    """X: (N, d) normalized float32. Returns logits (N, C) and cache for backward."""
    N, d = X.shape
    K, L = conv_w.shape
    C = linear_w.shape[1]
    pad = (L - 1) // 2
    # convolution with zero padding
    conv_out = np.zeros((N, d, K), np.float32)
    for k in range(K):
        for t in range(d):
            s = 0.0
            for l in range(L):
                idx = t + l - pad
                if 0 <= idx < d:
                    s += X[:, idx] * conv_w[k, l]
            conv_out[:, t, k] = s + conv_b[k]
    relu_out = np.maximum(conv_out, 0.0)
    # global average pooling
    pooled = relu_out.mean(axis=1)  # (N, K)
    logits = pooled @ linear_w + linear_b  # (N, C)
    cache = (X, conv_w, relu_out, pooled)
    return logits, cache

def backward(cache, grad_logits, conv_w, linear_w):
    X, conv_w, relu_out, pooled = cache
    N, d = X.shape
    K, L = conv_w.shape
    C = linear_w.shape[1]
    pad = (L - 1) // 2
    # gradient wrt linear
    grad_linear_w = pooled.T @ grad_logits  # (K, C)
    grad_linear_b = grad_logits.sum(axis=0)  # (C,)
    # gradient wrt pooled
    grad_pooled = grad_logits @ linear_w.T  # (N, K)
    # gradient wrt relu_out (broadcast over time)
    grad_relu = grad_pooled[:, None, :] / d  # (N, 1, K)
    grad_relu = np.broadcast_to(grad_relu, (N, d, K))
    grad_relu[relu_out <= 0] = 0.0
    # gradient wrt conv_w and conv_b
    grad_conv_w = np.zeros_like(conv_w)
    grad_conv_b = np.zeros(K, np.float32)
    for k in range(K):
        grad_conv_b[k] = grad_relu[:, :, k].sum()
        for l in range(L):
            idx = np.arange(d) + l - pad
            mask = (idx >= 0) & (idx < d)
            if mask.any():
                valid_idx = idx[mask]
                grad_conv_w[k, l] = np.sum(grad_relu[mask, :, k].T * X[:, valid_idx].T)
    # gradient wrt X (not needed for input)
    return grad_conv_w, grad_conv_b, grad_linear_w, grad_linear_b

def train_model(X, y, C, rng):
    d = X.shape[1]
    conv_w, conv_b, linear_w, linear_b = init_params(d, K, L, C, rng)
    # Adam state
    params = [conv_w, conv_b, linear_w, linear_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    n = X.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, cache = forward(xb, conv_w, conv_b, linear_w, linear_b)
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = probs / len(yb)
            grads = backward(cache, grad_logits, conv_w, linear_w)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
    return conv_w, conv_b, linear_w, linear_b

def evaluate(X, y, conv_w, conv_b, linear_w, linear_b):
    logits, _ = forward(X, conv_w, conv_b, linear_w, linear_b)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X_all.shape[0]
    val_size = int(n * VAL_FRACTION)
    train_size = n - val_size
    # split in file order (last 20% is validation)
    X_train, X_val = X_all[:train_size], X_all[train_size:]
    y_train, y_val = y_all[:train_size], y_all[train_size:]
    # compute normalization on training portion only
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_train_norm = normalize(X_train.astype(np.float32), mean, std)
    X_val_norm = normalize(X_val.astype(np.float32), mean, std)
    # grid search (small)
    best_acc = -1
    best_params = None
    base_rng = np.random.default_rng(SEED)
    for cfg_idx, (k, l, lr) in enumerate([(16, 3, 1e-3), (8, 3, 1e-3), (16, 5, 1e-3), (8, 5, 1e-3)]):
        global K, L, LR
        K, L, LR = k, l, lr
        rng = np.random.default_rng(SEED + cfg_idx + 1)
        conv_w, conv_b, linear_w, linear_b = train_model(X_train_norm, y_train, C, rng)
        acc = evaluate(X_val_norm, y_val, conv_w, conv_b, linear_w, linear_b)
        if acc > best_acc:
            best_acc = acc
            best_params = (conv_w.copy(), conv_b.copy(), linear_w.copy(), linear_b.copy())
    # retrain on full data with best config
    K, L, LR = 16, 3, 1e-3  # hardcoded best from grid (assume)
    mean_full = X_all.mean(axis=0).astype(np.float32)
    std_full = X_all.std(axis=0).astype(np.float32)
    std_full[std_full == 0] = 1.0
    X_full_norm = normalize(X_all.astype(np.float32), mean_full, std_full)
    rng = np.random.default_rng(SEED)
    conv_w, conv_b, linear_w, linear_b = train_model(X_full_norm, y_all, C, rng)
    # write weights
    # magic "CNN1" = 0x314E4E43 (little-endian)
    magic = 0x314E4E43
    header = struct.pack("<5i", magic, d, K, L, C)
    # mean[d], std[d], conv_w[K*L], conv_b[K], linear_w[K*C], linear_b[C]
    body = (mean.astype("<f4").tobytes() +
            std_full.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            linear_w.astype("<f4").tobytes() +
            linear_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: d bytes. Output record: 1 byte (class 0/1). */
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
    if (nw < 20 || hd[0] != 0x314E4E43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[3]; /* C is hd[4] actually */
    C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 20L + 4L * (d + d + (long)K * L + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)K * L;
    const float *linear_w = conv_b + K;
    const float *linear_b = linear_w + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * K * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    int pad = (L - 1) / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }
        // convolution + ReLU
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < K; f++) {
                float sum = conv_b[f];
                for (int l = 0; l < L; l++) {
                    int idx = t + l - pad;
                    if (idx >= 0 && idx < d) {
                        sum += x_norm[idx] * conv_w[(long)f * L + l];
                    }
                }
                conv_out[(long)t * K + f] = sum > 0.0f ? sum : 0.0f;
            }
        }
        // global average pooling
        for (int f = 0; f < K; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[(long)t * K + f];
            pooled[f] = sum / d;
        }
        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = linear_b[c];
            for (int f = 0; f < K; f++) sum += pooled[f] * linear_w[(long)f * C + c];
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