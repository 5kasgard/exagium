```hypothesis
Family: label-cnn1d (1D CNN with global max pooling). The 64-sample windows contain local temporal anomalies (spikes, level shifts, frequency changes) that are invisible to per-byte linear models. A small 1D convolution (8 filters, kernel 5) followed by global max pooling and a linear layer should capture these patterns with minimal parameters. If dev accuracy does not exceed label-linear by at least 1%, the hypothesis is falsified.
```

```python
import json, math, struct, sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NUM_FILTERS, KERNEL_SIZE = 8, 5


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
    C = card["classes"]
    d = X_bytes.shape[1]
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Per-position normalization
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-6
    X_norm = (X - mean) / std  # (N, d)

    # Initialize weights
    conv_w = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), size=(NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, dtype=np.float32)
    linear_w = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), size=(C, NUM_FILTERS)).astype(np.float32)
    linear_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, linear_w, linear_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_norm.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]  # (B, d)
            yy = y[idx]
            B = x.shape[0]

            # Forward: im2col convolution
            x_col = sliding_window_view(x, window_shape=KERNEL_SIZE, axis=1)  # (B, conv_len, KERNEL_SIZE)
            conv_out = np.einsum("blk,fk->blf", x_col, conv_w) + conv_b  # (B, conv_len, NUM_FILTERS)
            conv_out = np.maximum(conv_out, 0)  # ReLU
            # Global max pooling + argmax indices
            max_indices = conv_out.argmax(axis=1)  # (B, NUM_FILTERS)
            pooled = conv_out.max(axis=1)          # (B, NUM_FILTERS)
            # Linear
            logits = pooled @ linear_w.T + linear_b  # (B, C)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, C)

            # Backprop linear
            grad_linear_w = grad_logits.T @ pooled + L2 * linear_w
            grad_linear_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ linear_w  # (B, NUM_FILTERS)

            # Backprop max pooling
            grad_conv_out = np.zeros_like(conv_out)
            for b in range(B):
                for f in range(NUM_FILTERS):
                    grad_conv_out[b, max_indices[b, f], f] = grad_pooled[b, f]

            # Backprop ReLU
            grad_conv_out[conv_out == 0] = 0

            # Backprop convolution (using im2col)
            grad_conv_b = grad_conv_out.sum(axis=(0, 1))
            grad_conv_w = np.einsum("blk,blf->fk", x_col, grad_conv_out) + L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_linear_w, grad_linear_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights: magic, d, num_filters, kernel_size, C; then mean, std, conv_w, conv_b, linear_w, linear_b
    out = struct.pack("<5i", 0x434E4E31, d, NUM_FILTERS, KERNEL_SIZE, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += linear_w.astype("<f4").tobytes()
    out += linear_b.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], num_filters = hd[2], kernel_size = hd[3], C = hd[4];
    if (d != 64 || num_filters <= 0 || kernel_size <= 0 || C != 2) {
        fprintf(stderr, "bad weights dimensions\n"); return 3;
    }
    long expected = 20 + 4L * (2L * d + (long)num_filters * kernel_size + num_filters + (long)C * num_filters + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)num_filters * kernel_size;
    const float *linear_w = conv_b + num_filters;
    const float *linear_b = linear_w + (long)C * num_filters;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *pooled = malloc(sizeof(float) * num_filters);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution + ReLU + global max pooling
        int conv_len = d - kernel_size + 1;
        for (int f = 0; f < num_filters; f++) {
            float max_val = -1e30f;
            for (int t = 0; t < conv_len; t++) {
                float sum = conv_b[f];
                for (int ki = 0; ki < kernel_size; ki++) {
                    sum += norm[t + ki] * conv_w[f * kernel_size + ki];
                }
                float val = sum > 0 ? sum : 0;
                if (val > max_val) max_val = val;
            }
            pooled[f] = max_val;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = linear_b[c];
            for (int f = 0; f < num_filters; f++) {
                sum += pooled[f] * linear_w[c * num_filters + f];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```