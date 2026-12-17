```hypothesis
Family: label-cnn1d – a tiny 1D CNN with per-position normalization, one convolutional layer (ReLU), global average pooling, and a linear head. The 64-sample windows are quantized noisy sinusoids; anomalies (spikes, level shifts, frequency changes) create local or global temporal patterns that a linear model cannot capture well. A width-3 convolution with 16 filters adds only ~250 parameters and should raise dev accuracy above label-linear while keeping inference extremely fast (few hundred FLOPs/item). Failure: dev accuracy ≤ label-linear or instructions/item ≥ label-linear.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences (anomaly detection).
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 12345), single-thread, stdlib+numpy only.
Architecture: per-position z-score -> 1D conv (K filters, width W, padding same) -> ReLU -> global avg pool -> linear (2 classes).
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all data.
Weight format (little-endian): magic(0x434E4E31), d, K, W, C; float32 mean[d], std[d], conv_w[K*W], conv_b[K], lin_w[K*C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid for tuning split
GRID = [
    {"K": 8, "W": 3, "lr": 1e-3},
    {"K": 8, "W": 5, "lr": 1e-3},
    {"K": 16, "W": 3, "lr": 1e-3},
    {"K": 16, "W": 5, "lr": 1e-3},
    {"K": 32, "W": 3, "lr": 1e-3},
    {"K": 32, "W": 5, "lr": 1e-3},
    {"K": 8, "W": 3, "lr": 3e-3},
    {"K": 8, "W": 5, "lr": 3e-3},
    {"K": 16, "W": 3, "lr": 3e-3},
    {"K": 16, "W": 5, "lr": 3e-3},
    {"K": 32, "W": 3, "lr": 3e-3},
    {"K": 32, "W": 5, "lr": 3e-3},
]
BATCH = 64
EPOCHS = 20
L2 = 1e-4
SEED = 12345
MAGIC = 0x434E4E31  # 'CNN1'
VAL_FRACTION = 0.2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def zscore_per_position(X_train):
    """X_train: (n, d) uint8. Returns mean[d], std[d] as float32."""
    Xf = X_train.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def normalize(X, mean, std):
    return (X.astype(np.float32) - mean) / std


def init_params(K, W, C, rng):
    # conv_w: (K, W), conv_b: (K), lin_w: (K, C), lin_b: (C)
    conv_w = rng.normal(0, math.sqrt(2.0 / (W)), size=(K, W)).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    lin_w = rng.normal(0, math.sqrt(2.0 / K), size=(K, C)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    return conv_w, conv_b, lin_w, lin_b


def forward(X, conv_w, conv_b, lin_w, lin_b):
    """X: (B, d) normalized float32. Returns logits (B, C), and cache for backward."""
    B, d = X.shape
    K, W = conv_w.shape
    C = lin_w.shape[1]
    pad = W // 2
    # conv1d with padding same (zero pad)
    Xpad = np.pad(X, ((0, 0), (pad, pad)), mode='constant')
    # sliding window view: (B, d, W)
    windows = np.lib.stride_tricks.sliding_window_view(Xpad, W, axis=1)
    # conv: (B, d, K)
    conv_out = np.einsum('bdw,kw->bdk', windows, conv_w) + conv_b
    relu_out = np.maximum(conv_out, 0)
    # global average pooling over d
    pool_out = relu_out.mean(axis=1)  # (B, K)
    logits = pool_out @ lin_w + lin_b  # (B, C)
    cache = (X, windows, conv_out, relu_out, pool_out)
    return logits, cache


def loss_and_grad(logits, y, cache, conv_w, conv_b, lin_w, lin_b, L2):
    B, C = logits.shape
    K = conv_w.shape[0]
    # softmax cross-entropy
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    probs /= B  # dL/dlogits
    # linear grad
    X, windows, conv_out, relu_out, pool_out = cache
    d_lin_w = pool_out.T @ probs + L2 * lin_w
    d_lin_b = probs.sum(axis=0)
    d_pool = probs @ lin_w.T  # (B, K)
    # pool grad (avg over d)
    d_relu = d_pool[:, :, None] / X.shape[1]  # (B, K, 1) broadcast to (B, d, K)
    # ReLU grad
    d_conv = d_relu * (conv_out > 0)
    # conv grad
    d_conv_w = np.einsum('bdk,bdw->kw', d_conv, windows) + L2 * conv_w
    d_conv_b = d_conv.sum(axis=(0, 1))
    # input grad not needed
    return d_conv_w, d_conv_b, d_lin_w, d_lin_b


def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()


def train_model(X_tr, y_tr, X_val, y_val, K, W, lr, rng):
    C = 2
    conv_w, conv_b, lin_w, lin_b = init_params(K, W, C, rng)
    # Adam state
    params = [conv_w, conv_b, lin_w, lin_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    n = X_tr.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, cache = forward(xb, conv_w, conv_b, lin_w, lin_b)
            d_conv_w, d_conv_b, d_lin_w, d_lin_b = loss_and_grad(
                logits, yb, cache, conv_w, conv_b, lin_w, lin_b, L2)
            grads = [d_conv_w, d_conv_b, d_lin_w, d_lin_b]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    # validation accuracy
    val_logits, _ = forward(X_val, conv_w, conv_b, lin_w, lin_b)
    val_acc = accuracy(val_logits, y_val)
    return val_acc, (conv_w, conv_b, lin_w, lin_b)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # split: last 20% for validation (tuning split)
    n_val = int(n * VAL_FRACTION)
    n_tr = n - n_val
    X_tr, y_tr = X[:n_tr], y[:n_tr]
    X_val, y_val = X[n_tr:], y[n_tr:]

    # compute normalization on training split only
    mean, std = zscore_per_position(X_tr)
    X_tr_n = normalize(X_tr, mean, std)
    X_val_n = normalize(X_val, mean, std)

    # grid search on validation split
    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_hp = None
    best_params = None
    for hp in GRID:
        # deterministic seed per hp
        hp_seed = hash((hp["K"], hp["W"], hp["lr"])) & 0xFFFFFFFF
        hp_rng = np.random.default_rng(hp_seed)
        val_acc, params = train_model(X_tr_n, y_tr, X_val_n, y_val,
                                      hp["K"], hp["W"], hp["lr"], hp_rng)
        if val_acc > best_acc:
            best_acc = val_acc
            best_hp = hp
            best_params = params

    # retrain on full data with best hyperparameters
    X_full_n = normalize(X, mean, std)
    full_rng = np.random.default_rng(SEED)
    _, final_params = train_model(X_full_n, y, X_full_n, y,
                                  best_hp["K"], best_hp["W"], best_hp["lr"], full_rng)
    conv_w, conv_b, lin_w, lin_b = final_params

    # pack weights
    K, W = best_hp["K"], best_hp["W"]
    # sizes: mean[d], std[d], conv_w[K*W], conv_b[K], lin_w[K*C], lin_b[C]
    total_floats = 2*d + K*W + K + K*C + C
    expected_bytes = 16 + 4 * total_floats  # header 5 int32 = 20? Wait: we pack 5 ints (magic,d,K,W,C) = 20 bytes.
    # Actually struct.pack("<5i", ...) is 20 bytes.
    # Let's compute carefully.
    header = struct.pack("<5i", MAGIC, d, K, W, C)
    body = (mean.tobytes() + std.tobytes() +
            conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() + lin_b.astype("<f4").tobytes())
    out = header + body
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer.c: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weight format (little-endian):
 *   int32 magic(0x434E4E31), d, K, W, C
 *   float mean[d], std[d]
 *   float conv_w[K*W], conv_b[K]
 *   float lin_w[K*C], lin_b[C] */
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
    int d = hd[1], K = hd[2], W = hd[3], C = hd[4];
    if (C != 2 || d != 64 || K <= 0 || W <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected_floats = 2L * d + (long)K * W + K + (long)K * C + C;
    if (nw != 20 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)K * W;
    const float *lin_w = conv_b + K;
    const float *lin_b = lin_w + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int pad = W / 2;
    float *xpad = malloc(sizeof(float) * (d + 2 * pad));
    float *conv_out = malloc(sizeof(float) * d * K);
    float *relu_out = malloc(sizeof(float) * d * K);
    float *pool = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize and pad
        for (int j = 0; j < d; j++) {
            xpad[pad + j] = (xi[j] - mean[j]) / std[j];
        }
        for (int j = 0; j < pad; j++) {
            xpad[j] = 0.0f;
            xpad[pad + d + j] = 0.0f;
        }
        // conv1d
        for (int f = 0; f < K; f++) {
            const float *w = conv_w + f * W;
            for (int j = 0; j < d; j++) {
                float sum = conv_b[f];
                for (int ww = 0; ww < W; ww++) {
                    sum += xpad[j + ww] * w[ww];
                }
                conv_out[f * d + j] = sum;
                relu_out[f * d + j] = sum > 0.0f ? sum : 0.0f;
            }
        }
        // global average pooling
        for (int f = 0; f < K; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += relu_out[f * d + j];
            pool[f] = sum / d;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < K; f++) sum += pool[f] * lin_w[f * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```