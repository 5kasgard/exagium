```hypothesis
Family: label-cnn1d (1D CNN with global average pooling). The anomaly windows are short noisy sinusoids where anomalies (spike, level shift, frequency change) create local or global deviations. A 1D convolution with shared filters across time can learn to detect these patterns better than per-position linear models, while global average pooling aggregates temporal information. With only ~66 parameters, inference is extremely fast (few hundred FLOPs per item). If dev accuracy does not exceed label-linear, the hypothesis fails.
```

```python
"""label-cnn1d: 1D CNN with global average pooling for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
KERNEL_SIZE = 5
NUM_FILTERS = 8
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 100
SEED = 1

MAGIC = 0x434E4E31  # 'CNN1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64, f"Expected 64 bytes per record, got {d}"
    C = card["classes"]
    assert C == 2

    # Dequantize: (x+4)/8*255 rounded -> x in [-4,4]
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0  # (n, 64)
    X = X[:, :, np.newaxis]  # (n, 64, 1)

    rng = np.random.default_rng(SEED)

    # Initialize weights
    # Conv: (KERNEL_SIZE, NUM_FILTERS)
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), size=(KERNEL_SIZE, NUM_FILTERS)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, dtype=np.float32)
    # Linear: (NUM_FILTERS, C)
    W_lin = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), size=(NUM_FILTERS, C)).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    pad = KERNEL_SIZE // 2  # 2

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]  # (batch, 64, 1)
            y_batch = y[idx]
            batch_size = x_batch.shape[0]

            # Pad time dimension
            x_padded = np.pad(x_batch, ((0,0),(pad,pad),(0,0)), mode='constant')  # (batch, 64+2*pad, 1)

            # Conv forward: im2col via loop (since small)
            conv_out = np.zeros((batch_size, 64, NUM_FILTERS), dtype=np.float32)
            for i in range(64):
                window = x_padded[:, i:i+KERNEL_SIZE, 0]  # (batch, KERNEL_SIZE)
                conv_out[:, i, :] = window @ W_conv + b_conv  # (batch, NUM_FILTERS)

            relu_out = np.maximum(conv_out, 0)

            # Global average pooling
            pooled = np.mean(relu_out, axis=1)  # (batch, NUM_FILTERS)

            # Linear
            logits = pooled @ W_lin + b_lin  # (batch, C)

            # Softmax cross-entropy gradient
            logits_max = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(batch_size), y_batch] -= 1.0
            grad_logits /= batch_size

            # Backward linear
            grad_W_lin = pooled.T @ grad_logits + L2 * W_lin
            grad_b_lin = np.sum(grad_logits, axis=0)

            # Backward pooling: average pooling distributes gradient equally
            grad_pooled = grad_logits @ W_lin.T  # (batch, NUM_FILTERS)
            grad_relu = grad_pooled[:, np.newaxis, :] / 64.0  # (batch, 1, NUM_FILTERS) broadcast to (batch, 64, NUM_FILTERS)

            # Backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backward conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for i in range(64):
                window = x_padded[:, i:i+KERNEL_SIZE, 0]  # (batch, KERNEL_SIZE)
                grad_W_conv += window.T @ grad_conv[:, i, :]  # (KERNEL_SIZE, NUM_FILTERS)
            grad_b_conv = np.sum(grad_conv, axis=(0,1))
            grad_W_conv += L2 * W_conv

            # Update with Adam
            t += 1
            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    # Header: magic, d, kernel_size, num_filters, num_classes
    header = struct.pack("<5i", MAGIC, d, KERNEL_SIZE, NUM_FILTERS, C)
    # Weights in order: W_conv (KERNEL_SIZE * NUM_FILTERS), b_conv (NUM_FILTERS), W_lin (NUM_FILTERS * C), b_lin (C)
    out_bytes = header
    out_bytes += W_conv.astype("<f4").tobytes()
    out_bytes += b_conv.astype("<f4").tobytes()
    out_bytes += W_lin.astype("<f4").tobytes()
    out_bytes += b_lin.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out_bytes)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * 1D CNN with global average pooling. Input: 64 bytes per record. Output: 1 byte class. */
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
    if (nw < 20) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x434E4E31) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    int d = hdr[1];
    int kernel_size = hdr[2];
    int num_filters = hdr[3];
    int C = hdr[4];
    if (d != 64 || kernel_size != 5 || num_filters != 8 || C != 2) {
        fprintf(stderr, "bad weights: unexpected dimensions\n"); return 3; }
    long expected = 20 + (long)(kernel_size * num_filters + num_filters + num_filters * C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights: size mismatch %ld vs %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(wb + 20);
    float *W_conv = ptr; ptr += kernel_size * num_filters;
    float *b_conv = ptr; ptr += num_filters;
    float *W_lin = ptr; ptr += num_filters * C;
    float *b_lin = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float conv_out[64][8];
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float input[64];
        for (int j = 0; j < d; j++) {
            input[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }

        int pad = kernel_size / 2;
        for (int t = 0; t < 64; t++) {
            for (int f = 0; f < num_filters; f++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < kernel_size; kk++) {
                    int idx = t + kk - pad;
                    float val = (idx >= 0 && idx < 64) ? input[idx] : 0.0f;
                    sum += val * W_conv[kk * num_filters + f];
                }
                conv_out[t][f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        for (int f = 0; f < num_filters; f++) {
            float sum = 0.0f;
            for (int t = 0; t < 64; t++) sum += conv_out[t][f];
            pooled[f] = sum / 64.0f;
        }

        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < num_filters; f++) {
                sum += pooled[f] * W_lin[f * C + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```