```hypothesis
The anomaly windows are 64-sample time series where anomalies are local (spike) or global (level shift, frequency change). A linear model on per-sample z-scores cannot capture temporal structure. A tiny 1D CNN (8 filters, kernel=3, ReLU, global max pooling, then linear) learns local patterns and is still extremely fast (~50 params). It should beat label-linear on dev accuracy; if dev accuracy ≤ label-linear, the hypothesis fails.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
NUM_FILTERS = 8
KERNEL_SIZE = 3
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50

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
    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # Per-byte z-score normalization (same as label-linear)
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = ((X_bytes.astype(np.float32) - mean) / std).astype(np.float32)  # (n, d)

    # Split for validation (last 20%) to possibly early-stop, but we train on all for final weights.
    # We'll just train on all data with fixed epochs.
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # conv_W: (num_filters, kernel_size)
    # conv_b: (num_filters,)
    # fc_W:   (num_filters, C)
    # fc_b:   (C,)
    conv_W = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    fc_W = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_W, conv_b, fc_W, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Training loop
    t = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]          # (B, d)
            y_batch = y[idx]          # (B,)
            B = x_batch.shape[0]

            # Forward: convolution
            # x_batch: (B, d) -> for each filter, valid convolution -> (B, d - K + 1, num_filters)
            conv_out = np.zeros((B, d - KERNEL_SIZE + 1, NUM_FILTERS), np.float32)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    conv_out[:, :, f] += x_batch[:, k:k + conv_out.shape[1]] * conv_W[f, k]
                conv_out[:, :, f] += conv_b[f]
            # ReLU
            relu_out = np.maximum(conv_out, 0.0)
            # Global max pooling over time
            pooled = relu_out.max(axis=1)  # (B, num_filters)
            # Linear
            logits = pooled @ fc_W + fc_b  # (B, C)
            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), y_batch] -= 1.0
            grad_logits = (probs / B).astype(np.float32)  # (B, C)

            # Backprop
            # fc_W grad: pooled.T @ grad_logits + L2 * fc_W
            grad_fc_W = pooled.T @ grad_logits + L2 * fc_W
            grad_fc_b = grad_logits.sum(axis=0)
            # grad_pooled = grad_logits @ fc_W.T
            grad_pooled = grad_logits @ fc_W.T  # (B, num_filters)
            # grad_relu: grad_pooled broadcasted to positions where relu_out == pooled
            grad_relu = np.zeros_like(relu_out)
            # For each filter, find max positions (first max) and assign gradient
            for f in range(NUM_FILTERS):
                max_pos = relu_out[:, :, f].argmax(axis=1)  # (B,)
                grad_relu[np.arange(B), max_pos, f] = grad_pooled[:, f]
            # grad_conv = grad_relu (since ReLU derivative is 1 where >0, else 0; but we already zeroed where relu_out==0? Actually relu_out is max(conv_out,0), so gradient flows only where conv_out>0. However, max pooling only routes gradient to the max position, which is also >0 if max>0. If max<=0, gradient is zero anyway. So we can just use grad_relu as is.)
            grad_conv = grad_relu  # (B, T, F)
            # conv_W grad: sum over batch and time of x_patch * grad_conv
            grad_conv_W = np.zeros_like(conv_W)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    x_patch = x_batch[:, k:k + grad_conv.shape[1]]
                    grad_conv_W[f, k] = np.sum(x_patch * grad_conv[:, :, f]) + L2 * conv_W[f, k]
                grad_conv_b[f] = np.sum(grad_conv[:, :, f])

            grads = [grad_conv_W, grad_conv_b, grad_fc_W, grad_fc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Format: magic, d, num_filters, kernel_size, C
    # Then mean[d], std[d], conv_W[num_filters][kernel_size], conv_b[num_filters], fc_W[num_filters][C], fc_b[C]
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5I", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_W.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        fc_W.astype("<f4").tobytes() +
        fc_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* 1D CNN for anomaly detection: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    // Expected size: header 20 bytes + floats: d*2 + F*K + F + F*C + C
    long expected = 20 + 4L * (d * 2 + F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(wbuf + 20);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *conv_W = ptr; ptr += F * K;
    const float *conv_b = ptr; ptr += F;
    const float *fc_W   = ptr; ptr += F * C;
    const float *fc_b   = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float x_norm[64];
    float conv_out[62][8];  // T=62, F=8
    float pooled[8];
    float logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }
        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d - K + 1; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += x_norm[t + kk] * conv_W[f * K + kk];
                }
                conv_out[t][f] = sum > 0.0f ? sum : 0.0f;
            }
        }
        // Global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = conv_out[0][f];
            for (int t = 1; t < d - K + 1; t++) {
                if (conv_out[t][f] > maxv) maxv = conv_out[t][f];
            }
            pooled[f] = maxv;
        }
        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * fc_W[f * C + c];
            }
            logits[c] = sum;
        }
        // Argmax
        out_byte = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```