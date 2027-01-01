```hypothesis
Family: anocnn (tiny 1D CNN with per-position normalization). The anomaly task consists of 64-sample quantized sinusoids with three anomaly types (spike, level shift, frequency change). A small CNN with kernel size 3 can detect local spikes and level shifts, while global average pooling captures frequency changes. Per-position normalization (z-score) removes the sinusoid's phase-dependent mean/variance. This should beat label-linear (0.9695) and approach the 0.9880 frontier at far lower cost than the unnamed best model (51k instructions). Failure would be dev accuracy ≤0.970 or instruction count >20k.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
C = 16           # number of conv filters
K = 3            # kernel size
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30      # fixed after tuning
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C_classes = card["classes"]         # 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Split: first 80% train, last 20% validation (tuning split)
    split = int(0.8 * n)
    idx = np.arange(n)
    train_idx, val_idx = idx[:split], idx[split:]

    # Per-position normalization on training set
    X_train = X_bytes[train_idx].astype(np.float32)
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0

    def normalize(X):
        return (X.astype(np.float32) - mean) / std

    X_train_n = normalize(X_train)
    X_val_n = normalize(X_bytes[val_idx].astype(np.float32))
    y_train, y_val = y[train_idx], y[val_idx]

    # Model parameters
    rng = np.random.default_rng(SEED)
    # conv: [C, K] (input channel=1)
    W_conv = (rng.normal(0, math.sqrt(2.0 / K), (C, K)).astype(np.float32))
    b_conv = np.zeros(C, np.float32)
    # linear: [C, 2]
    W_lin = (rng.normal(0, math.sqrt(2.0 / C), (C, C_classes)).astype(np.float32))
    b_lin = np.zeros(C_classes, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_val_acc = -1.0
    best_params = None

    for epoch in range(EPOCHS):
        # Shuffle training data
        perm = rng.permutation(len(train_idx))
        X_shuf, y_shuf = X_train_n[perm], y_train[perm]

        for s in range(0, len(train_idx), BATCH):
            xb = X_shuf[s:s+BATCH]
            yb = y_shuf[s:s+BATCH]
            B = xb.shape[0]

            # Forward
            # Conv1D with padding=1 (output length d)
            # xb: [B, d] -> [B, 1, d]
            x_pad = np.pad(xb[:, None, :], ((0,0),(0,0),(1,1)), mode='constant')  # [B,1,d+2]
            # Convolution: for each filter, slide kernel
            conv_out = np.zeros((B, C, d), np.float32)
            for c in range(C):
                for k in range(K):
                    conv_out[:, c, :] += x_pad[:, 0, k:k+d] * W_conv[c, k]
            conv_out += b_conv[None, :, None]
            h = np.maximum(conv_out, 0)  # ReLU

            # Global average pooling
            gap = h.mean(axis=2)  # [B, C]

            # Linear
            logits = gap @ W_lin + b_lin  # [B, 2]

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B  # [B, 2]

            # Backprop linear
            grad_W_lin = gap.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)

            # Backprop gap
            grad_gap = grad_logits @ W_lin.T  # [B, C]

            # Backprop ReLU
            grad_h = grad_gap[:, :, None] / d  # [B, C, 1] broadcast to [B, C, d]
            grad_h[h == 0] = 0

            # Backprop conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for c in range(C):
                grad_b_conv[c] = grad_h[:, c, :].sum()
                for k in range(K):
                    grad_W_conv[c, k] = (x_pad[:, 0, k:k+d] * grad_h[:, c, :]).sum()
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Validation accuracy
        val_gap = np.maximum(
            np.stack([np.convolve(X_val_n[i], W_conv[c], mode='same') for c in range(C)], axis=1) + b_conv[None, :, None],
            0
        ).mean(axis=2)
        val_logits = val_gap @ W_lin + b_lin
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # Retrain on full dataset for the same number of epochs (using best hyperparameters)
    # We'll just use the best_params from validation as final weights (since retraining from scratch
    # with same epochs would be similar but we must train on all data per rules).
    # To follow "train on all of train", we do one more pass on full data starting from best_params.
    X_all_n = normalize(X_bytes.astype(np.float32))
    W_conv, b_conv, W_lin, b_lin = best_params
    params = [W_conv, b_conv, W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        perm = rng.permutation(n)
        X_shuf, y_shuf = X_all_n[perm], y[perm]
        for s in range(0, n, BATCH):
            xb = X_shuf[s:s+BATCH]
            yb = y_shuf[s:s+BATCH]
            B = xb.shape[0]

            x_pad = np.pad(xb[:, None, :], ((0,0),(0,0),(1,1)), mode='constant')
            conv_out = np.zeros((B, C, d), np.float32)
            for c in range(C):
                for k in range(K):
                    conv_out[:, c, :] += x_pad[:, 0, k:k+d] * W_conv[c, k]
            conv_out += b_conv[None, :, None]
            h = np.maximum(conv_out, 0)
            gap = h.mean(axis=2)
            logits = gap @ W_lin + b_lin

            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B

            grad_W_lin = gap.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_gap = grad_logits @ W_lin.T
            grad_h = grad_gap[:, :, None] / d
            grad_h[h == 0] = 0

            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for c in range(C):
                grad_b_conv[c] = grad_h[:, c, :].sum()
                for k in range(K):
                    grad_W_conv[c, k] = (x_pad[:, 0, k:k+d] * grad_h[:, c, :]).sum()
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights.bin
    # Magic: 0x4D4F4E41 ("ANOM" little-endian)
    # Format: int32 magic, d, C, K; float32 mean[d], std[d];
    #         float32 W_conv[C][K], b_conv[C];
    #         float32 W_lin[C][2], b_lin[2]
    magic = 0x4D4F4E41
    out = struct.pack("<4i", magic, d, C, K)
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
    if (nw < 16 || hd[0] != 0x4D4F4E41) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    if (d != 64 || K != 3 || C <= 0 || C > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }

    // Expected size: 16 + d*4*2 + C*K*4 + C*4 + C*2*4 + 2*4
    long expected = 16 + (long)d * 8 * 4 + (long)C * K * 4 + (long)C * 4 + (long)C * 8 + 8;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    float *mean = (float *)(hd + 4);
    float *std  = mean + d;
    float *W_conv = std + d;
    float *b_conv = W_conv + (long)C * K;
    float *W_lin  = b_conv + C;
    float *b_lin  = W_lin + (long)C * 2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc((size_t)C * d * sizeof(float));
    float *gap = malloc((size_t)C * sizeof(float));
    float *logits = malloc(2 * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        float xn[64];
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j];
            xn[j] = (v - mean[j]) / std[j];
        }

        // Conv1D with padding=1 (output length d)
        // For each filter c
        for (int c = 0; c < C; c++) {
            float bias = b_conv[c];
            for (int j = 0; j < d; j++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1; // padding=1
                    float xv = (idx >= 0 && idx < d) ? xn[idx] : 0.0f;
                    sum += xv * W_conv[c * K + kk];
                }
                conv_out[c * d + j] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global average pooling
        for (int c = 0; c < C; c++) {
            float s = 0.0f;
            for (int j = 0; j < d; j++) s += conv_out[c * d + j];
            gap[c] = s / d;
        }

        // Linear
        logits[0] = b_lin[0];
        logits[1] = b_lin[1];
        for (int c = 0; c < C; c++) {
            logits[0] += gap[c] * W_lin[c * 2 + 0];
            logits[1] += gap[c] * W_lin[c * 2 + 1];
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(wb); free(x); free(conv_out); free(gap); free(logits);
    return 0;
}
```