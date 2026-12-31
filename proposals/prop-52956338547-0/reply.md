```hypothesis
Family: label-cnn1d. A tiny 1D CNN (8 filters, kernel 5, global average pooling, linear head) captures local temporal patterns (spikes, level shifts, frequency changes) that a linear model misses. The model has only ~66 learnable parameters plus per-position normalization, so inference is fast. If dev accuracy does not exceed 0.97 (beating label-linear's 0.9695) or instruction cost exceeds 50k per item, the approach fails.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: per-position normalization -> Conv1d(1,8,k=5,pad=same) -> ReLU -> GlobalAvgPool -> Linear(8,2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights file: magic 0x434E4E31, d, k, F, C; float32 mean[d], std[d], conv_w[F,k], conv_b[F], lin_w[F,C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
KERNEL_SIZE = 5
NUM_FILTERS = 8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def conv1d_forward(x, W, b):  # x: (N, d), W: (F, k), b: (F) -> (N, F, d)
    N, d = x.shape
    F, k = W.shape
    pad = k // 2
    x_pad = np.pad(x, ((0,0),(pad,pad)), mode='constant')  # (N, d+2*pad)
    # im2col: (N*d, k)
    cols = np.lib.stride_tricks.sliding_window_view(x_pad, k, axis=1).reshape(N*d, k)
    out = cols @ W.T + b  # (N*d, F)
    return out.reshape(N, d, F).transpose(0, 2, 1)  # (N, F, d)

def conv1d_backward(x, grad_out, W):  # x: (N, d), grad_out: (N, F, d), W: (F, k)
    N, d = x.shape
    F, k = W.shape
    pad = k // 2
    x_pad = np.pad(x, ((0,0),(pad,pad)), mode='constant')  # (N, d+2*pad)
    # grad_W: (F, k)
    grad_out_flat = grad_out.transpose(0, 2, 1).reshape(N*d, F)  # (N*d, F)
    cols = np.lib.stride_tricks.sliding_window_view(x_pad, k, axis=1).reshape(N*d, k)  # (N*d, k)
    grad_W = grad_out_flat.T @ cols  # (F, k)
    # grad_b: (F,)
    grad_b = grad_out_flat.sum(axis=0)
    # grad_x: (N, d)
    # rotate W 180 degrees for full convolution gradient
    W_rot = W[:, ::-1]
    grad_out_pad = np.pad(grad_out.transpose(0, 2, 1), ((0,0),(pad,pad)), mode='constant')  # (N, d+2*pad, F)
    cols_grad = np.lib.stride_tricks.sliding_window_view(grad_out_pad, k, axis=1).reshape(N*d, k, F)  # (N*d, k, F)
    grad_x_flat = np.einsum('ijk,jk->i', cols_grad, W_rot.T)  # (N*d,)
    grad_x = grad_x_flat.reshape(N, d)
    return grad_W, grad_b, grad_x

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X_bytes.shape[1]
    C = card["classes"]
    assert d == 64 and C == 2 and KERNEL_SIZE == 5 and NUM_FILTERS == 8

    rng = np.random.default_rng(SEED)

    # Per-position normalization
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std  # (N, d)

    # Initialize parameters
    # Conv: (F, k)
    W_conv = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    # Linear: (F, C)
    W_lin = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    n = X_norm.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_norm[idx]  # (B, d)
            yy = y[idx]

            # Forward
            conv_out = conv1d_forward(x, W_conv, b_conv)  # (B, F, d)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=2)  # (B, F)
            logits = pool_out @ W_lin + b_lin  # (B, C)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)  # (B, C)

            # Backward linear
            grad_W_lin = pool_out.T @ grad_logits + L2 * W_lin  # (F, C)
            grad_b_lin = grad_logits.sum(axis=0)  # (C,)
            grad_pool = grad_logits @ W_lin.T  # (B, F)

            # Backward ReLU
            grad_relu = grad_pool[:, :, None] * (conv_out > 0)  # (B, F, d)

            # Backward conv
            grad_W_conv, grad_b_conv, grad_x = conv1d_backward(x, grad_relu, W_conv)
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    # magic, d, k, F, C
    header = struct.pack("<5i", 0x434E4E31, d, KERNEL_SIZE, NUM_FILTERS, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_lin.astype("<f4").tobytes() +
        b_lin.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output record: 1 byte (class 0/1).
 * Weights format: magic 0x434E4E31, d, k, F, C; float32 mean[d], std[d], conv_w[F][k], conv_b[F], lin_w[F][C], lin_b[C]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || k != 5 || F != 8 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }

    // Expected size: header(20) + mean[64]*4 + std[64]*4 + conv_w[8*5]*4 + conv_b[8]*4 + lin_w[8*2]*4 + lin_b[2]*4
    long expected = 20 + (64+64+40+8+16+2)*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *p = (float *)(wb + 20);
    float *mean = p; p += d;
    float *std = p; p += d;
    float *conv_w = p; p += F * k;
    float *conv_b = p; p += F;
    float *lin_w = p; p += F * C;
    float *lin_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *conv_out = malloc(F * d * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *norm = malloc(d * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1d with padding same (k=5, pad=2)
        int pad = k / 2;
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * k;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < k; kk++) {
                    int idx = t + kk - pad;
                    if (idx >= 0 && idx < d) sum += norm[idx] * w[kk];
                }
                conv_out[f * d + t] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[f * d + t];
            pool_out[f] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * lin_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```