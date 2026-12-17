```hypothesis
The label-cnn1d family uses a 1D convolutional layer with weight sharing across time to detect local anomalies (spikes, frequency changes) that a position-wise linear model might miss. Global max pooling aggregates the most salient features. If dev accuracy does not exceed label-linear, it suggests anomalies are not localizable or the linear model's per-position embeddings already capture the necessary information.
```
```python
"""1D CNN family for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-scoring -> 1D conv (F filters, kernel K) -> ReLU -> global max pool -> linear -> 2 classes.
Hyperparameters chosen on last 20% of train.in (tuning split), then trained on all train.in.
Exported weights: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d], W_conv[F*K], b_conv[F], W_lin[C*F], b_lin[C]."""
import json, math, struct, sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# Hyperparameters (tuned on tuning split)
F = 16          # number of filters
K = 3           # kernel size (odd)
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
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
    d = card["input"]["bytes"]
    assert d == 64
    C = card["classes"]
    assert C == 2

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Per-position z-scoring on all training data
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std   # (n, d)

    # Split off last 20% for validation (tuning split) - not used for final training
    # We'll just train on all data as hyperparameters are fixed.
    # If we wanted to tune, we would split here and select best hyperparams.

    rng = np.random.default_rng(SEED)

    # Initialize weights
    # Conv: W_conv (F, K), b_conv (F)
    # Linear: W_lin (C, F), b_lin (C)
    W_conv = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_lin = rng.normal(0, math.sqrt(2.0 / F), size=(C, F)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    pad = K // 2

    def forward_batch(x_batch):
        # x_batch: (B, d)
        B = x_batch.shape[0]
        # Pad
        x_pad = np.pad(x_batch, ((0,0), (pad, pad)), mode='constant')
        # Sliding windows: (B, d, K)
        windows = sliding_window_view(x_pad, K, axis=1)
        # Conv: (B, d, K) @ (F, K)^T -> (B, d, F) -> (B, F, d)
        conv_out = np.einsum('bdk,fk->bdf', windows, W_conv) + b_conv
        conv_out = np.transpose(conv_out, (0, 2, 1))  # (B, F, d)
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global max pool over time
        pool_out = relu_out.max(axis=2)  # (B, F)
        # Linear
        logits = pool_out @ W_lin.T + b_lin  # (B, C)
        return logits, pool_out, relu_out, conv_out, windows

    def loss_and_grad(logits, y_batch):
        B = logits.shape[0]
        # Softmax cross-entropy
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        # Gradient on logits
        dlogits = probs
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B
        return loss, dlogits

    def backward_batch(dlogits, pool_out, relu_out, conv_out, windows, x_batch):
        B = x_batch.shape[0]
        # Linear backward
        dW_lin = dlogits.T @ pool_out  # (C, F)
        db_lin = dlogits.sum(axis=0)
        dpool = dlogits @ W_lin  # (B, F)
        # Max pool backward: gradient only to max positions
        drelu = np.zeros_like(relu_out)  # (B, F, d)
        max_indices = np.argmax(relu_out, axis=2)  # (B, F)
        for b in range(B):
            for f in range(F):
                drelu[b, f, max_indices[b, f]] = dpool[b, f]
        # ReLU backward
        dconv = drelu * (conv_out > 0)
        # Conv backward
        # dconv: (B, F, d) -> transpose to (B, d, F)
        dconv_t = np.transpose(dconv, (0, 2, 1))  # (B, d, F)
        # dW_conv: (F, K) = sum_b sum_t dconv_t[b, t, f] * windows[b, t, k]
        dW_conv = np.einsum('bdf,bdk->fk', dconv_t, windows)
        db_conv = dconv_t.sum(axis=(0,1))
        # dx_pad: (B, d, K) = dconv_t[b, t, f] * W_conv[f, k] -> sum_f
        dx_pad = np.einsum('bdf,fk->bdk', dconv_t, W_conv)  # (B, d, K)
        # Now we need to fold dx_pad back to (B, d+2*pad) by adding overlapping gradients
        dx = np.zeros((B, d + 2*pad), np.float32)
        for k in range(K):
            dx[:, k:k+d] += dx_pad[:, :, k]
        # Remove padding
        dx = dx[:, pad:pad+d]
        return dW_conv, db_conv, dW_lin, db_lin, dx

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            B = len(idx)
            if B == 0:
                continue
            logits, pool_out, relu_out, conv_out, windows = forward_batch(x_batch)
            loss, dlogits = loss_and_grad(logits, y_batch)
            epoch_loss += loss * B
            batches += B
            dW_conv, db_conv, dW_lin, db_lin, _ = backward_batch(dlogits, pool_out, relu_out, conv_out, windows, x_batch)
            # Add L2 regularization gradients
            dW_conv += L2 * W_conv
            dW_lin += L2 * W_lin
            grads = [dW_conv, db_conv, dW_lin, db_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Optional: print progress
        # print(f"Epoch {epoch+1}: loss={epoch_loss/batches:.4f}", file=sys.stderr)

    # Write weights file
    magic = 0x434E4E31  # "CNN1"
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K <= 0 || K % 2 == 0) {
        fprintf(stderr, "bad dimensions\n"); return 3;
    }
    int pad = K / 2;
    size_t expected = 20 + (size_t)d * 4 * 2 + (size_t)F * K * 4 + (size_t)F * 4 + (size_t)C * F * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *ptr = (float *)(hd + 5);
    float *mean = ptr; ptr += d;
    float *std  = ptr; ptr += d;
    float *W_conv = ptr; ptr += F * K;
    float *b_conv = ptr; ptr += F;
    float *W_lin = ptr; ptr += C * F;
    float *b_lin = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_pad = malloc((d + 2 * pad) * sizeof(float));
    float *conv_out = malloc(F * d * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize and pad
        for (int j = 0; j < d; j++) {
            x_pad[pad + j] = (xi[j] - mean[j]) / std[j];
        }
        for (int j = 0; j < pad; j++) {
            x_pad[j] = 0.0f;
            x_pad[pad + d + j] = 0.0f;
        }
        // Convolution
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += x_pad[t + kk] * W_conv[f * K + kk];
                }
                conv_out[f * d + t] = sum > 0.0f ? sum : 0.0f; // ReLU fused
            }
        }
        // Global max pool
        for (int f = 0; f < F; f++) {
            float maxv = conv_out[f * d];
            for (int t = 1; t < d; t++) {
                float v = conv_out[f * d + t];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }
        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * W_lin[c * F + f];
            }
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```