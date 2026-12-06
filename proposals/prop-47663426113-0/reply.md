```hypothesis
Family: label-cnn. A tiny convolutional neural network (one 3x3 conv layer with 8 filters, ReLU, global average pooling, and a linear classifier) exploits the 2D spatial structure of the 8x8 optdigits images. It should surpass label-linear (0.9613) by capturing local stroke patterns, while remaining extremely fast and parameter-efficient (~170 params). If dev accuracy is below 0.96, the CNN offers no advantage over linear models for this dataset.
```

```python
import json
import math
import struct
import sys

import numpy as np

# Fixed hyperparameter grid for tuning (last 20% of train.in)
GRID = [
    {"lr": 0.01, "filters": 8, "l2": 1e-4, "epochs": 30},
    {"lr": 0.003, "filters": 8, "l2": 1e-4, "epochs": 30},
    {"lr": 0.01, "filters": 16, "l2": 1e-3, "epochs": 30},
    {"lr": 0.003, "filters": 16, "l2": 1e-3, "epochs": 30},
]
SEED = 1
BATCH = 64


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4 : i + 4 + k])
        i += 4 + k
    return out


def im2col(x, k, pad=1, stride=1):
    """x: (N, H, W, C) -> (N*H_out*W_out, C*k*k)"""
    N, H, W, C = x.shape
    H_out = (H + 2 * pad - k) // stride + 1
    W_out = (W + 2 * pad - k) // stride + 1
    x_pad = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode="constant")
    cols = np.zeros((N * H_out * W_out, C * k * k), dtype=np.float32)
    idx = 0
    for n in range(N):
        for h in range(H_out):
            for w in range(W_out):
                patch = x_pad[n, h * stride : h * stride + k, w * stride : w * stride + k, :]
                cols[idx] = patch.reshape(-1)
                idx += 1
    return cols, (N, H_out, W_out, C)


def col2im(cols, x_shape, k, pad=1, stride=1):
    """cols: (N*H_out*W_out, C*k*k) -> (N, H, W, C)"""
    N, H, W, C = x_shape
    H_out = (H + 2 * pad - k) // stride + 1
    W_out = (W + 2 * pad - k) // stride + 1
    x_pad = np.zeros((N, H + 2 * pad, W + 2 * pad, C), dtype=np.float32)
    idx = 0
    for n in range(N):
        for h in range(H_out):
            for w in range(W_out):
                patch = cols[idx].reshape(C, k, k).transpose(1, 2, 0)
                x_pad[n, h * stride : h * stride + k, w * stride : w * stride + k, :] += patch
                idx += 1
    if pad > 0:
        return x_pad[:, pad:-pad, pad:-pad, :]
    return x_pad


def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    N = logits.shape[0]
    loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(N), y] -= 1.0
    grad /= N
    return loss, grad, probs


def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()


def train_cnn(X, y, X_val, y_val, cfg, rng):
    """Train CNN, return (weights_dict, val_acc)."""
    N, d = X.shape
    side = int(math.sqrt(d))
    assert side * side == d
    C_in = 1
    K = 3
    F = cfg["filters"]
    C_out = 10

    # Initialize weights
    scale = math.sqrt(2.0 / (C_in * K * K))
    W_conv = (rng.normal(0, scale, (F, C_in * K * K))).astype(np.float32)
    b_conv = np.zeros(F, dtype=np.float32)
    scale2 = math.sqrt(2.0 / F)
    W_fc = (rng.normal(0, scale2, (F, C_out))).astype(np.float32)
    b_fc = np.zeros(C_out, dtype=np.float32)

    # Adam state
    params = [W_conv, b_conv, W_fc, b_fc]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(cfg["epochs"]):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s : s + BATCH]
            x = X[idx].reshape(-1, side, side, C_in)
            yy = y[idx]

            # Forward
            cols, out_shape = im2col(x, K)
            conv_out = cols @ W_conv.T + b_conv  # (N*H*W, F)
            relu_out = np.maximum(conv_out, 0)
            # Global average pooling
            N_batch = x.shape[0]
            H_out, W_out = out_shape[1], out_shape[2]
            pool_out = relu_out.reshape(N_batch, H_out * W_out, F).mean(axis=1)  # (N_batch, F)
            logits = pool_out @ W_fc + b_fc

            # Loss
            loss, grad_logits, _ = softmax_cross_entropy(logits, yy)

            # Backward
            grad_W_fc = pool_out.T @ grad_logits
            grad_b_fc = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_fc.T  # (N_batch, F)

            # Global avg pool backward
            grad_relu = np.repeat(grad_pool[:, None, :], H_out * W_out, axis=1).reshape(-1, F) / (H_out * W_out)

            # ReLU backward
            grad_conv = grad_relu * (conv_out > 0)

            # Conv backward
            grad_W_conv = grad_conv.T @ cols
            grad_b_conv = grad_conv.sum(axis=0)
            grad_cols = grad_conv @ W_conv
            grad_x = col2im(grad_cols, x.shape, K)

            # Add L2
            grad_W_conv += cfg["l2"] * W_conv
            grad_W_fc += cfg["l2"] * W_fc

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            lr = cfg["lr"]
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1**t)
                v_hat = v[i] / (1 - beta2**t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    # Evaluate on validation
    x_val = X_val.reshape(-1, side, side, C_in)
    cols_val, out_shape_val = im2col(x_val, K)
    conv_val = cols_val @ W_conv.T + b_conv
    relu_val = np.maximum(conv_val, 0)
    N_val = x_val.shape[0]
    H_out_val, W_out_val = out_shape_val[1], out_shape_val[2]
    pool_val = relu_val.reshape(N_val, H_out_val * W_out_val, F).mean(axis=1)
    logits_val = pool_val @ W_fc + b_fc
    val_acc = accuracy(logits_val, y_val)

    weights = {
        "W_conv": W_conv,
        "b_conv": b_conv,
        "W_fc": W_fc,
        "b_fc": b_fc,
    }
    return weights, val_acc


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    side = int(math.sqrt(d))
    assert side * side == d, "Input bytes must be a perfect square for CNN"

    # Split: last 20% for tuning
    n = X_all.shape[0]
    split = int(0.8 * n)
    X_train, X_tune = X_all[:split], X_all[split:]
    y_train, y_tune = y_all[:split], y_all[split:]

    # Normalization per pixel (on training split only)
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_train_n = (X_train - mean) / std
    X_tune_n = (X_tune - mean) / std

    # Grid search on tuning split
    rng = np.random.default_rng(SEED)
    best_cfg = None
    best_acc = -1.0
    best_weights = None
    for cfg in GRID:
        # Use a deterministic seed per config
        cfg_rng = np.random.default_rng(SEED + hash(str(cfg)) % 2**32)
        weights, val_acc = train_cnn(X_train_n, y_train, X_tune_n, y_tune, cfg, cfg_rng)
        if val_acc > best_acc:
            best_acc = val_acc
            best_cfg = cfg
            best_weights = weights
    print(f"Best config: {best_cfg}, val_acc: {best_acc:.4f}", file=sys.stderr)

    # Retrain on all data with best config
    X_all_n = (X_all - mean) / std
    final_rng = np.random.default_rng(SEED + 12345)
    final_weights, _ = train_cnn(X_all_n, y_all, X_all_n, y_all, best_cfg, final_rng)

    # Pack weights for infer.c
    # Header: magic, d, side, F, K, C
    F = best_cfg["filters"]
    K = 3
    magic = 0x434E4E31  # "CNN1"
    header = struct.pack("<6i", magic, d, side, F, K, C)
    # mean, std (d each)
    body = mean.astype("<f4").tobytes() + std.astype("<f4").tobytes()
    # conv weights: (F, C_in*K*K) -> row-major
    body += final_weights["W_conv"].astype("<f4").tobytes()
    body += final_weights["b_conv"].astype("<f4").tobytes()
    # fc weights: (F, C)
    body += final_weights["W_fc"].astype("<f4").tobytes()
    body += final_weights["b_fc"].astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(header + body)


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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], side = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != side * side || K != 3 || C != 10 || F <= 0 || F > 256) {
        fprintf(stderr, "bad weights dimensions\n"); return 3;
    }
    long expected_floats = 2L * d + (long)F * d + F + (long)F * C + C; // mean, std, W_conv, b_conv, W_fc, b_fc
    if (nw != 24 + 4L * expected_floats) {
        fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, 24 + 4L * expected_floats);
        return 3;
    }
    const float *mean = (const float *)(hd + 6);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)F * d;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_img = malloc(sizeof(float) * d);
    float *col_buf = malloc(sizeof(float) * d * F); // im2col buffer: (side*side) * (F) but we need (side*side) * (C_in*K*K) -> we'll compute on the fly
    // Actually we can avoid large buffer by doing direct convolution loops.
    // Since side=8, K=3, F=8, we can just use nested loops.
    // We'll allocate temporary arrays for conv output and pool.
    float *conv_out = malloc(sizeof(float) * side * side * F);
    float *pool_out = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) {
            in_img[j] = (xi[j] - mean[j]) / std[j];
        }
        // Convolution: 3x3, padding=1, stride=1, F filters
        // Input: side x side x 1 (C_in=1)
        // Weight: F x (1*3*3)
        for (int f = 0; f < F; f++) {
            const float *w = W_conv + f * 9;
            float bias = b_conv[f];
            for (int h = 0; h < side; h++) {
                for (int w_ = 0; w_ < side; w_++) {
                    float sum = bias;
                    for (int kh = 0; kh < 3; kh++) {
                        int ih = h - 1 + kh;
                        if (ih < 0 || ih >= side) continue;
                        for (int kw = 0; kw < 3; kw++) {
                            int iw = w_ - 1 + kw;
                            if (iw < 0 || iw >= side) continue;
                            float val = in_img[ih * side + iw];
                            sum += val * w[kh * 3 + kw];
                        }
                    }
                    conv_out[(h * side + w_) * F + f] = sum > 0 ? sum : 0; // ReLU fused
                }
            }
        }
        // Global average pooling over side x side
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int hw = 0; hw < side * side; hw++) {
                sum += conv_out[hw * F + f];
            }
            pool_out[f] = sum / (side * side);
        }
        // FC layer
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * W_fc[f * C + c];
            }
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```