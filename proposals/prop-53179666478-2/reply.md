```hypothesis
We propose a tiny 1D CNN family "tinycnn" with one convolutional layer (16 filters, kernel 3), ReLU, global average pooling, and a linear output layer. It should capture local temporal patterns (spikes, level shifts, frequency changes) better than per-byte linear models while remaining extremely lightweight (~3k instructions/item). If it fails to exceed label-linear accuracy, it would indicate that the anomalies are not well captured by local convolutions or that the model capacity is too limited.
```

```python
"""Tiny 1D CNN for anomaly detection: one conv layer + ReLU + global avg pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format: magic 0x54434E31, d, C_out, kernel_size, classes; then float32 arrays:
conv_w[C_out][kernel_size], conv_b[C_out], fc_w[classes][C_out], fc_b[classes]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
C_OUT = 16
KERNEL_SIZE = 3
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Normalize to [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5  # (n, d)

    rng = np.random.default_rng(SEED)

    # Initialize weights
    # conv_w: (C_OUT, KERNEL_SIZE)
    conv_w = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (C_OUT, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(C_OUT, dtype=np.float32)
    # fc_w: (C, C_OUT)
    fc_w = rng.normal(0, math.sqrt(2.0 / C_OUT), (C, C_OUT)).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(x_batch):
        # x_batch: (B, d)
        B = x_batch.shape[0]
        # Conv1d with padding=1 (output length d)
        # We'll implement as valid convolution on padded input
        x_pad = np.pad(x_batch, ((0,0), (1,1)), mode='constant')  # (B, d+2)
        # Compute conv: for each filter, slide kernel
        conv_out = np.zeros((B, d, C_OUT), dtype=np.float32)
        for i in range(d):
            window = x_pad[:, i:i+KERNEL_SIZE]  # (B, KERNEL_SIZE)
            conv_out[:, i, :] = window @ conv_w.T + conv_b  # (B, C_OUT)
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global average pooling over time
        pooled = relu_out.mean(axis=1)  # (B, C_OUT)
        # Linear
        logits = pooled @ fc_w.T + fc_b  # (B, C)
        return logits, pooled, relu_out, conv_out

    def loss_grad(logits, y_batch):
        # Softmax cross-entropy gradient
        B = logits.shape[0]
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        grad_logits = probs / B  # (B, C)
        return grad_logits

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            B = x_batch.shape[0]

            # Forward
            logits, pooled, relu_out, conv_out = forward(x_batch)

            # Backward
            grad_logits = loss_grad(logits, y_batch)  # (B, C)

            # FC gradients
            grad_fc_w = grad_logits.T @ pooled + L2 * fc_w  # (C, C_OUT)
            grad_fc_b = grad_logits.sum(axis=0)             # (C,)

            # Pooled gradients
            grad_pooled = grad_logits @ fc_w  # (B, C_OUT)

            # ReLU gradients
            grad_relu = grad_pooled[:, None, :] / d  # (B, 1, C_OUT) broadcast over time
            grad_relu[relu_out == 0] = 0

            # Conv gradients
            # conv_w: (C_OUT, KERNEL_SIZE)
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            x_pad = np.pad(x_batch, ((0,0), (1,1)), mode='constant')
            for i in range(d):
                window = x_pad[:, i:i+KERNEL_SIZE]  # (B, KERNEL_SIZE)
                grad_conv_w += (grad_relu[:, i, :].T @ window)  # (C_OUT, KERNEL_SIZE)
                grad_conv_b += grad_relu[:, i, :].sum(axis=0)
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    magic = 0x54434E31  # 'TCN1'
    header = struct.pack("<5i", magic, d, C_OUT, KERNEL_SIZE, C)
    weight_bytes = header
    weight_bytes += conv_w.astype("<f4").tobytes()
    weight_bytes += conv_b.astype("<f4").tobytes()
    weight_bytes += fc_w.astype("<f4").tobytes()
    weight_bytes += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(weight_bytes)

if __name__ == "__main__":
    main()
```

```c
/* Tiny 1D CNN inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class index (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C_OUT = hd[2], KERNEL_SIZE = hd[3], C = hd[4];
    if (d != 64 || KERNEL_SIZE != 3 || C != 2 || C_OUT <= 0 || C_OUT > 64) {
        fprintf(stderr, "bad weights header\n"); return 3; }

    size_t expected = 20 + (size_t)(C_OUT * KERNEL_SIZE + C_OUT + C * C_OUT + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_w = (const float *)(hd + 5);
    const float *conv_b = conv_w + C_OUT * KERNEL_SIZE;
    const float *fc_w = conv_b + C_OUT;
    const float *fc_b = fc_w + C * C_OUT;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *conv_out = (float *)malloc(sizeof(float) * d * C_OUT);
    float *pooled = (float *)malloc(sizeof(float) * C_OUT);
    float *logits = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input to [-1, 1]
        float x_norm[64];
        for (int j = 0; j < d; j++) x_norm[j] = (xi[j] - 127.5f) / 127.5f;

        // Conv1d with padding=1
        for (int t = 0; t < d; t++) {
            for (int c = 0; c < C_OUT; c++) {
                float sum = conv_b[c];
                for (int kk = 0; kk < KERNEL_SIZE; kk++) {
                    int idx = t + kk - 1; // because padding=1
                    float val = (idx >= 0 && idx < d) ? x_norm[idx] : 0.0f;
                    sum += val * conv_w[c * KERNEL_SIZE + kk];
                }
                conv_out[t * C_OUT + c] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global average pooling
        for (int c = 0; c < C_OUT; c++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[t * C_OUT + c];
            pooled[c] = sum / d;
        }

        // Linear layer
        for (int cl = 0; cl < C; cl++) {
            float sum = fc_b[cl];
            for (int c = 0; c < C_OUT; c++) sum += pooled[c] * fc_w[cl * C_OUT + c];
            logits[cl] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++) if (logits[cl] > logits[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }

    free(conv_out); free(pooled); free(logits);
    return 0;
}
```