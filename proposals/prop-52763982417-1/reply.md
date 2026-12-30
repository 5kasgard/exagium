```hypothesis
The anomaly detection task involves 64-sample quantized sinusoids with rare injected anomalies (spikes, level shifts, frequency changes). A linear model on per-byte embeddings (label-linear) ignores local temporal structure. A small 1D CNN with a few filters can learn local derivatives and patterns, then global max-pooling aggregates the most salient anomaly responses. This should exceed label-linear's ~0.97 accuracy. If dev accuracy does not surpass 0.97, the hypothesis fails.
```

```python
"""label-conv1d: 1D CNN with per-position normalization, 8 filters (kernel 3), ReLU, global max-pool, linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
OUT_CHANNELS = 8
KERNEL_SIZE = 3
PADDING = 1  # same padding

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Per-position normalization (ordinal)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = ((X - mean) / std).astype(np.float32)  # (N, d)

    # Model parameters
    # conv_weight: (out_channels, in_channels, kernel_size) -> (8,1,3)
    conv_weight = rng.normal(0, math.sqrt(2.0 / (1 * KERNEL_SIZE)), (OUT_CHANNELS, 1, KERNEL_SIZE)).astype(np.float32)
    conv_bias = np.zeros(OUT_CHANNELS, np.float32)
    # linear_weight: (C, OUT_CHANNELS)
    linear_weight = rng.normal(0, math.sqrt(2.0 / OUT_CHANNELS), (C, OUT_CHANNELS)).astype(np.float32)
    linear_bias = np.zeros(C, np.float32)

    params = [conv_weight, conv_bias, linear_weight, linear_bias]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    # Precompute indices for im2col? Since d=64 small, we can do direct convolution in Python loops but vectorized over batch.
    # We'll implement forward/backward with explicit loops over filters and positions for clarity.
    # For speed, we can use numpy's stride tricks, but given N=4000, batch=64, it's fine.

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x = X_norm[idx]  # (B, d)
            yy = y[idx]
            B = x.shape[0]

            # Forward
            # Conv1d with padding=1: output length = d
            conv_out = np.zeros((B, OUT_CHANNELS, d), np.float32)
            for c in range(OUT_CHANNELS):
                w = conv_weight[c, 0]  # (3,)
                b = conv_bias[c]
                # valid convolution with padding 1
                conv_out[:, c, 0] = b + x[:, 0] * w[1] + x[:, 1] * w[2]  # left pad 0
                conv_out[:, c, 1:-1] = b + x[:, :-2] * w[0] + x[:, 1:-1] * w[1] + x[:, 2:] * w[2]
                conv_out[:, c, -1] = b + x[:, -2] * w[0] + x[:, -1] * w[1]  # right pad 0
            relu_out = np.maximum(conv_out, 0)
            # Global max pool over time
            pool_out = relu_out.max(axis=2)  # (B, OUT_CHANNELS)
            # Linear
            logits = pool_out @ linear_weight.T + linear_bias  # (B, C)

            # Softmax cross-entropy loss and gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, C)

            # Backward linear
            grad_linear_weight = grad_logits.T @ pool_out  # (C, OUT_CHANNELS)
            grad_linear_bias = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ linear_weight  # (B, OUT_CHANNELS)

            # Backward max pool: route gradient to max positions
            grad_relu = np.zeros_like(relu_out)
            # Find argmax indices along time axis
            argmax = relu_out.argmax(axis=2)  # (B, OUT_CHANNELS)
            for b in range(B):
                for c in range(OUT_CHANNELS):
                    grad_relu[b, c, argmax[b, c]] = grad_pool[b, c]

            # Backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backward conv
            grad_conv_weight = np.zeros_like(conv_weight)
            grad_conv_bias = np.zeros_like(conv_bias)
            # We don't need grad_input for further layers
            for c in range(OUT_CHANNELS):
                g = grad_conv[:, c]  # (B, d)
                grad_conv_bias[c] = g.sum()
                # gradient for w[0], w[1], w[2]
                # w[0] multiplies x[:, :-2] for positions 1:-1
                grad_conv_weight[c, 0, 0] = (g[:, 1:-1] * x[:, :-2]).sum()
                grad_conv_weight[c, 0, 1] = (g[:, 0] * x[:, 0] + (g[:, 1:-1] * x[:, 1:-1]).sum() + g[:, -1] * x[:, -1])
                grad_conv_weight[c, 0, 2] = (g[:, 0] * x[:, 1] + (g[:, 1:-1] * x[:, 2:]).sum())
            # Add L2 regularization
            grad_conv_weight += L2 * conv_weight
            grad_linear_weight += L2 * linear_weight

            # Adam update
            grads = [grad_conv_weight, grad_conv_bias, grad_linear_weight, grad_linear_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    # Magic: 0x434E4E31 ('CNN1')
    # Header: magic, d, C, kernel_size, out_channels (5 int32)
    # Then float32 arrays in order: mean[d], std[d], conv_weight[out_channels*kernel_size], conv_bias[out_channels],
    # linear_weight[C*out_channels], linear_bias[C]
    header = struct.pack("<5i", 0x434E4E31, d, C, KERNEL_SIZE, OUT_CHANNELS)
    body = (
        mean.tobytes() +
        std.tobytes() +
        conv_weight.astype("<f4").tobytes() +
        conv_bias.astype("<f4").tobytes() +
        linear_weight.astype("<f4").tobytes() +
        linear_bias.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3], OC = hd[4];
    if (d != 64 || C != 2 || K != 3 || OC != 8) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    long expected = 20 + 4L * (2*d + OC*K + OC + C*OC + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std = ptr; ptr += d;
    const float *conv_weight = ptr; ptr += OC * K;
    const float *conv_bias = ptr; ptr += OC;
    const float *linear_weight = ptr; ptr += C * OC;
    const float *linear_bias = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float norm[64];
    float conv_out[8][64];
    float pool_out[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }
        // Conv1d with padding=1
        for (int c = 0; c < OC; c++) {
            const float *w = conv_weight + c * K;
            float b = conv_bias[c];
            // position 0
            conv_out[c][0] = b + norm[0] * w[1] + norm[1] * w[2];
            // positions 1..62
            for (int t = 1; t < d-1; t++) {
                conv_out[c][t] = b + norm[t-1] * w[0] + norm[t] * w[1] + norm[t+1] * w[2];
            }
            // position 63
            conv_out[c][d-1] = b + norm[d-2] * w[0] + norm[d-1] * w[1];
        }
        // ReLU + Global max pool
        for (int c = 0; c < OC; c++) {
            float maxv = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[c][t];
                if (v > maxv) maxv = v;
            }
            pool_out[c] = maxv > 0 ? maxv : 0;
        }
        // Linear
        for (int c = 0; c < C; c++) {
            float sum = linear_bias[c];
            const float *lw = linear_weight + c * OC;
            for (int k = 0; k < OC; k++) sum += pool_out[k] * lw[k];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```