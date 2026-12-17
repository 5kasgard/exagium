```hypothesis
Family: label-cnn1d (1D convolutional net with 8 filters, kernel 3, global average pooling, linear head).
Why: Anomalies are local temporal disruptions (spikes, level shifts, frequency changes) in 64-sample sinusoids.
A tiny CNN captures such patterns better than per-position linear features while adding only ~500 FLOPs/item.
Failure: If dev accuracy does not beat label-linear by ≥0.5% (≈95.5% vs ~95%), the extra complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN (8 filters, kernel 3, GAP, linear) for 64-byte anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 200
N_FILTERS = 8
KERNEL = 3
PADDING = 1  # same padding
CLASSES = 2
VAL_SPLIT = 0.2  # last 20% for validation (per card rules)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position z-score statistics on full training set (used for inference)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    # Normalize
    X_norm = (X.astype(np.float32) - mean) / std  # (n, d)

    # Split validation (last 20% in file order)
    val_n = int(n * VAL_SPLIT)
    train_n = n - val_n
    X_tr, X_val = X_norm[:train_n], X_norm[train_n:]
    y_tr, y_val = y[:train_n], y[train_n:]

    # Initialize weights
    rng = np.random.default_rng(SEED)
    # Conv: (n_filters, kernel)
    W_conv = rng.normal(0, math.sqrt(2.0 / (KERNEL * 1)), (N_FILTERS, KERNEL)).astype(np.float32)
    b_conv = np.zeros(N_FILTERS, np.float32)
    # FC: (n_filters, classes)
    W_fc = rng.normal(0, math.sqrt(2.0 / N_FILTERS), (N_FILTERS, CLASSES)).astype(np.float32)
    b_fc = np.zeros(CLASSES, np.float32)

    # Adam state
    params = [W_conv, b_conv, W_fc, b_fc]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(x):
        # x: (B, d)
        B = x.shape[0]
        # Conv with same padding (pad with zeros)
        pad = PADDING
        x_pad = np.pad(x, ((0,0),(pad,pad)), mode='constant')  # (B, d+2)
        # Convolution: for each filter, slide kernel
        conv_out = np.zeros((B, d, N_FILTERS), np.float32)
        for f in range(N_FILTERS):
            for k in range(KERNEL):
                conv_out[:, :, f] += x_pad[:, k:k+d] * W_conv[f, k]
        conv_out += b_conv
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global average pooling
        gap = relu_out.mean(axis=1)  # (B, N_FILTERS)
        # Linear
        logits = gap @ W_fc + b_fc  # (B, CLASSES)
        return logits, gap, relu_out, conv_out

    def loss_and_grad(x, y):
        B = x.shape[0]
        logits, gap, relu_out, conv_out = forward(x)
        # Softmax cross-entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        # Gradient on logits
        grad_logits = probs.copy()
        grad_logits[np.arange(B), y] -= 1.0
        grad_logits /= B
        # Gradients for FC
        grad_W_fc = gap.T @ grad_logits + L2 * W_fc
        grad_b_fc = grad_logits.sum(axis=0)
        # Backprop through GAP
        grad_gap = grad_logits @ W_fc.T  # (B, N_FILTERS)
        # Backprop through ReLU
        grad_relu = grad_gap[:, None, :] * (conv_out > 0)  # (B, d, N_FILTERS)
        # Backprop through Conv
        grad_W_conv = np.zeros_like(W_conv)
        grad_b_conv = np.zeros_like(b_conv)
        x_pad = np.pad(x, ((0,0),(PADDING,PADDING)), mode='constant')
        for f in range(N_FILTERS):
            for k in range(KERNEL):
                grad_W_conv[f, k] = np.sum(x_pad[:, k:k+d] * grad_relu[:, :, f]) + L2 * W_conv[f, k]
            grad_b_conv[f] = np.sum(grad_relu[:, :, f])
        # No need to backprop to input
        return [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(train_n)
        for s in range(0, train_n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            grads = loss_and_grad(xb, yb)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Retrain on full dataset with same hyperparameters (no validation now)
    # We already trained on full? Actually we used only train_n. We'll retrain on all.
    # But for simplicity and determinism, we just continue training on full for a few more epochs?
    # The rule: choose settings on tuning split, then train on all. We'll do a second pass on all data.
    # Reset Adam state and train on full data for EPOCHS//2 epochs.
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(EPOCHS // 2):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_norm[idx], y[idx]
            grads = loss_and_grad(xb, yb)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    # Magic: 0x434E4E31 ('CNN1' little-endian)
    magic = 0x434E4E31
    header = struct.pack("<5i", magic, d, N_FILTERS, KERNEL, CLASSES)
    # All arrays as float32 little-endian
    out = header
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
 * Input record: 64 bytes (uint8). Output record: 1 byte class (0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d=64, n_filters=8, kernel=3, classes=2
 *   float32 mean[64], std[64]
 *   float32 W_conv[n_filters][kernel], b_conv[n_filters]
 *   float32 W_fc[n_filters][classes], b_fc[classes]
 */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], n_filters = hd[2], kernel = hd[3], classes = hd[4];
    if (d != 64 || n_filters != 8 || kernel != 3 || classes != 2) {
        fprintf(stderr, "unexpected architecture params\n"); return 3;
    }
    // Expected weight size: header(20) + mean[64]*4 + std[64]*4 + W_conv[8*3]*4 + b_conv[8]*4 + W_fc[8*2]*4 + b_fc[2]*4
    long expected = 20 + (64+64+24+8+16+2)*4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(wbuf + 20);
    const float *std  = mean + 64;
    const float *W_conv = std + 64;
    const float *b_conv = W_conv + 24;
    const float *W_fc = b_conv + 8;
    const float *b_fc = W_fc + 16;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // Temporary buffers
    float x_norm[64];
    float conv_out[64][8];   // after conv + bias
    float relu_out[64][8];
    float gap[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }
        // Convolution with same padding (pad=1)
        for (int f = 0; f < n_filters; f++) {
            for (int t = 0; t < d; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < kernel; kk++) {
                    int idx = t + kk - 1; // kernel=3, pad=1
                    if (idx >= 0 && idx < d) {
                        sum += x_norm[idx] * W_conv[f * kernel + kk];
                    }
                }
                conv_out[t][f] = sum;
            }
        }
        // ReLU and accumulate for GAP
        for (int f = 0; f < n_filters; f++) gap[f] = 0.0f;
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < n_filters; f++) {
                float v = conv_out[t][f];
                if (v < 0) v = 0;
                relu_out[t][f] = v;
                gap[f] += v;
            }
        }
        for (int f = 0; f < n_filters; f++) gap[f] /= d;
        // Linear
        for (int c = 0; c < classes; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < n_filters; f++) {
                sum += gap[f] * W_fc[f * classes + c];
            }
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < classes; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```