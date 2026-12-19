```hypothesis
Family: label-conv1d (tiny 1D CNN with global average pooling).  
Why: Anomalies are temporal patterns (spike, level shift, frequency change) that a per-position linear model cannot capture jointly. A 1D convolution with a few filters learns local motifs; global pooling aggregates them into a fixed-size representation for the final linear layer.  
Failure signal: If dev accuracy does not exceed label-linear, the anomalies are not exploitable by local translation-invariant features at this scale.
```

```python
"""label-conv1d: tiny 1D CNN for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position ordinal normalization -> Conv1d(8 filters, kernel=5, padding=2) -> ReLU
-> GlobalAveragePool -> Linear(8->2). Trained with Adam (lr=3e-3, L2=1e-4). Deterministic seed=1."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
NUM_FILTERS = 8
KERNEL_SIZE = 5
PADDING = (KERNEL_SIZE - 1) // 2  # =2 for kernel=5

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
    C = card["classes"]
    d = X.shape[1]  # 64
    assert d == 64 and C == 2 and NUM_FILTERS > 0 and KERNEL_SIZE % 2 == 1

    rng = np.random.default_rng(SEED)

    # Per-position normalization (ordinal)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = ((X - mean) / std).astype(np.float32)  # (n, d)

    # Initialize parameters
    # Conv weights: (num_filters, kernel_size)
    fan_in = KERNEL_SIZE
    conv_W = (rng.normal(0, math.sqrt(2.0 / fan_in), (NUM_FILTERS, KERNEL_SIZE))).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    # Linear weights: (num_filters, C)
    linear_W = (rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C))).astype(np.float32)
    linear_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, linear_W, linear_b]
    param_names = ['conv_W', 'conv_b', 'linear_W', 'linear_b']
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    n = X_norm.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_steps = min(MAX_EPOCHS * steps_per_epoch, math.ceil(SAMPLES / BATCH))

    # Precompute indices for convolution (valid convolution with padding)
    # We'll implement convolution as matrix multiplication for simplicity and speed.
    # For each position, we have a receptive field of KERNEL_SIZE.
    # Construct a Toeplitz matrix? Since n is small (4000), we can just do explicit loops in Python but vectorized over batch.
    # We'll write a function that does forward and backward for a batch.

    def forward_batch(x_batch):  # x_batch: (b, d)
        b = x_batch.shape[0]
        # Convolution with padding
        # Pad x_batch on both sides
        x_pad = np.pad(x_batch, ((0,0), (PADDING, PADDING)), mode='constant')  # (b, d+2*pad)
        # Create sliding windows: (b, d, kernel_size)
        windows = np.lib.stride_tricks.sliding_window_view(x_pad, KERNEL_SIZE, axis=1)  # (b, d, kernel_size)
        # Conv: (b, d, kernel_size) @ (kernel_size, num_filters) -> (b, d, num_filters)
        conv_out = np.einsum('bdk,kf->bdf', windows, conv_W) + conv_b  # (b, d, num_filters)
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global average pooling over d
        pooled = relu_out.mean(axis=1)  # (b, num_filters)
        # Linear
        logits = pooled @ linear_W + linear_b  # (b, C)
        return conv_out, relu_out, pooled, logits

    def softmax_cross_entropy_grad(logits, y_batch):
        # logits: (b, C), y_batch: (b,)
        b = logits.shape[0]
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(b), y_batch] -= 1.0
        return probs / b  # gradient w.r.t logits

    for step in range(max_steps):
        if step % steps_per_epoch == 0:
            order = rng.permutation(n)
        batch_idx = order[(step % steps_per_epoch) * BATCH : (step % steps_per_epoch + 1) * BATCH]
        x_batch = X_norm[batch_idx]
        y_batch = y[batch_idx]

        # Forward
        conv_out, relu_out, pooled, logits = forward_batch(x_batch)
        # Loss gradient
        grad_logits = softmax_cross_entropy_grad(logits, y_batch)  # (b, C)

        # Backward linear
        grad_linear_W = pooled.T @ grad_logits  # (num_filters, C)
        grad_linear_b = grad_logits.sum(axis=0)  # (C,)
        grad_pooled = grad_logits @ linear_W.T  # (b, num_filters)

        # Backward pooling (average over d)
        grad_relu = grad_pooled[:, None, :] / d  # (b, 1, num_filters) broadcast to (b, d, num_filters)

        # Backward ReLU
        grad_conv = grad_relu * (conv_out > 0)  # (b, d, num_filters)

        # Backward convolution
        # grad_conv: (b, d, num_filters)
        # windows: (b, d, kernel_size)
        # grad_conv_W = sum_b sum_d windows[b,d,:] * grad_conv[b,d,f] -> (kernel_size, num_filters)
        grad_conv_W = np.einsum('bdk,bdf->kf', windows, grad_conv)
        grad_conv_b = grad_conv.sum(axis=(0,1))  # (num_filters,)

        # Add L2 regularization gradients
        grad_conv_W += L2 * conv_W
        grad_linear_W += L2 * linear_W

        grads = [grad_conv_W, grad_conv_b, grad_linear_W, grad_linear_b]

        # Adam update
        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m[i] = 0.9 * m[i] + 0.1 * gr
            v[i] = 0.999 * v[i] + 0.001 * gr * gr
            m_hat = m[i] / (1 - 0.9 ** t)
            v_hat = v[i] / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # After training, write weights file
    # Magic: 0x434F4E56 ('CONV' in little-endian: 0x56,0x4E,0x4F,0x43)
    magic = 0x434F4E56
    # Sizes: d, num_filters, kernel_size, C
    # Data order: mean[d], std[d], conv_W[num_filters][kernel_size], conv_b[num_filters],
    #             linear_W[num_filters][C], linear_b[C]
    # All float32.
    out = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_W.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += linear_W.astype("<f4").tobytes()
    out += linear_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Each input record is 64 bytes; output is one byte (class index 0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1];          // 64
    int num_filters = hd[2]; // 8
    int kernel_size = hd[3]; // 5
    int C = hd[4];          // 2
    int padding = (kernel_size - 1) / 2; // 2

    // Expected weight file size:
    // 5 int32 (20 bytes) + float32 arrays:
    // mean[d], std[d], conv_W[num_filters][kernel_size], conv_b[num_filters],
    // linear_W[num_filters][C], linear_b[C]
    long expected = 20
        + 4L * d                     // mean
        + 4L * d                     // std
        + 4L * num_filters * kernel_size // conv_W
        + 4L * num_filters           // conv_b
        + 4L * num_filters * C       // linear_W
        + 4L * C;                    // linear_b
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std = ptr; ptr += d;
    const float *conv_W = ptr; ptr += (long)num_filters * kernel_size;
    const float *conv_b = ptr; ptr += num_filters;
    const float *linear_W = ptr; ptr += (long)num_filters * C;
    const float *linear_b = ptr; // ptr += C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * num_filters * sizeof(float));
    float *pooled = malloc(num_filters * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution with padding (constant zero padding)
        // For each filter f, compute conv_out[pos][f] for pos=0..d-1
        for (int f = 0; f < num_filters; f++) {
            const float *w = conv_W + f * kernel_size;
            for (int p = 0; p < d; p++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < kernel_size; kk++) {
                    int idx = p + kk - padding;
                    if (idx >= 0 && idx < d) {
                        sum += x_norm[idx] * w[kk];
                    }
                }
                // ReLU
                conv_out[p * num_filters + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < num_filters; f++) {
            float sum = 0.0f;
            for (int p = 0; p < d; p++) {
                sum += conv_out[p * num_filters + f];
            }
            pooled[f] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = linear_b[c];
            for (int f = 0; f < num_filters; f++) {
                sum += pooled[f] * linear_W[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_norm); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```