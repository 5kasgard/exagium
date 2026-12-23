```hypothesis
Propose a 1D convolutional neural network (family label-tcn) with 16 filters of kernel size 5, ReLU, global average pooling, and a dense output layer. The 64-sample windows are standardized per position. Anomalies (spikes, level shifts, frequency changes) are local temporal patterns that a small CNN can detect better than a linear model. If dev accuracy does not exceed label-linear by at least 0.5%, the hypothesis fails.
```

```python
"""1D CNN for anomaly detection on 64-byte windows (label-tcn).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
NUM_FILTERS = 16
KERNEL_SIZE = 5
PAD = (KERNEL_SIZE - 1) // 2  # 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kernel_size, pad):
    """x: (B, L) -> (B, L, kernel_size) with zero padding."""
    B, L = x.shape
    x_pad = np.pad(x, ((0, 0), (pad, pad)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(x_pad, kernel_size, axis=1)
    return cols  # (B, L, kernel_size)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64

    # Per-position standardization
    rng = np.random.default_rng(SEED)
    X = X_bytes.astype(np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std
    X = X.astype(np.float32)

    # Model parameters
    # Conv: (F, K)
    W_conv = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    # Dense: (F, C)
    C = card["classes"]
    W_dense = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    b_dense = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        """x: (B, 64) -> logits (B, C)"""
        cols = im2col(x, KERNEL_SIZE, PAD)  # (B, 64, 5)
        conv_out = cols @ W_conv.T + b_conv  # (B, 64, F)
        relu_out = np.maximum(conv_out, 0)
        pool_out = relu_out.mean(axis=1)  # (B, F)
        logits = pool_out @ W_dense + b_dense  # (B, C)
        return logits, cols, relu_out, pool_out

    def softmax_grad(logits, y):
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(y)), y] -= 1.0
        return probs / len(y)

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, cols, relu_out, pool_out = forward(xb)
            g = softmax_grad(logits, yb)  # (B, C)

            # Dense gradients
            dW_dense = pool_out.T @ g + L2 * W_dense
            db_dense = g.sum(axis=0)

            # Pooling gradient: (B, F)
            g_pool = g @ W_dense.T
            # ReLU gradient
            g_relu = g_pool[:, None, :] * (relu_out > 0)  # (B, 64, F)
            # Conv gradients
            # g_relu: (B, 64, F), cols: (B, 64, K)
            dW_conv = np.einsum('bij,bik->jk', g_relu, cols) + L2 * W_conv
            db_conv = g_relu.sum(axis=(0, 1))

            grads = [dW_conv, db_conv, dW_dense, db_dense]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x54434E31  # "TCN1"
    out = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_dense.astype("<f4").tobytes()
    out += b_dense.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* 1D CNN inference for label-tcn: ./infer weights.bin in.rec N */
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20
        + 4L * d          // mean
        + 4L * d          // std
        + 4L * F * K      // W_conv
        + 4L * F          // b_conv
        + 4L * F * C      // W_dense
        + 4L * C;         // b_dense
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    float *ptr = (float *)(hd + 5);
    float *mean = ptr; ptr += d;
    float *std  = ptr; ptr += d;
    float *W_conv = ptr; ptr += F * K;
    float *b_conv = ptr; ptr += F;
    float *W_dense = ptr; ptr += F * C;
    float *b_dense = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *inp = malloc(d * sizeof(float));
    float *padded = malloc((d + 2 * (K/2)) * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Standardize
        for (int j = 0; j < d; j++) inp[j] = (xi[j] - mean[j]) / std[j];

        // Pad with zeros
        int pad = K / 2;
        memset(padded, 0, (d + 2*pad) * sizeof(float));
        memcpy(padded + pad, inp, d * sizeof(float));

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float bf = b_conv[f];
            for (int t = 0; t < d; t++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) sum += padded[t + kk] * wf[kk];
                conv_out[t * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[t * F + f];
            pool_out[f] = sum / d;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * W_dense[f * C + c];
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