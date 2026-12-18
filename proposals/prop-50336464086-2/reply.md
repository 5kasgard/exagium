```hypothesis
Family: label-cnn1d. A tiny 1D CNN (8 filters, kernel=3, padding=1) with ReLU, global average pooling, and a linear head. It captures local temporal patterns (spikes, level shifts, frequency changes) that per-position logistic regression misses. If dev accuracy does not exceed label-linear, the anomalies are not local or the model is too small.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 1e-3
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8
L2 = 1e-4
BATCH = 64
EPOCHS = 50
NUM_FILTERS = 8
KERNEL_SIZE = 3  # fixed
PADDING = 1       # fixed, so output length = input length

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
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position normalization (ordinal)
    rng = np.random.default_rng(SEED)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = ((X.astype(np.float32) - mean) / std)  # (n, d)

    # Parameters (float32)
    # conv_w: (F, K), conv_b: (F,)
    # linear_w: (C, F), linear_b: (C,)
    scale = math.sqrt(6.0 / (KERNEL_SIZE + NUM_FILTERS))
    conv_w = (rng.uniform(-scale, scale, (NUM_FILTERS, KERNEL_SIZE))).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    scale2 = math.sqrt(6.0 / (NUM_FILTERS + C))
    linear_w = (rng.uniform(-scale2, scale2, (C, NUM_FILTERS))).astype(np.float32)
    linear_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, linear_w, linear_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Pre-padded buffer for convolution (n, d+2)
    pad_width = PADDING
    X_pad = np.pad(X_norm, ((0,0), (pad_width, pad_width)), mode='constant')

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_pad[idx]          # (B, d+2)
            yy = y[idx]
            B = len(yy)

            # Forward
            # Convolution: (B, F, d)
            conv_out = np.zeros((B, NUM_FILTERS, d), np.float32)
            for f in range(NUM_FILTERS):
                # vectorized over batch and positions
                conv_out[:, f, :] = (
                    x[:, :d] * conv_w[f, 0] +
                    x[:, 1:d+1] * conv_w[f, 1] +
                    x[:, 2:d+2] * conv_w[f, 2] +
                    conv_b[f]
                )
            relu = np.maximum(conv_out, 0)
            # Global average pooling
            pooled = relu.mean(axis=2)                     # (B, F)
            logits = pooled @ linear_w.T + linear_b        # (B, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B                        # (B, C)

            # Backprop
            # linear_w, linear_b
            grad_linear_w = grad_logits.T @ pooled + L2 * linear_w
            grad_linear_b = grad_logits.sum(axis=0)
            # pooled gradient
            grad_pooled = grad_logits @ linear_w           # (B, F)
            # ReLU gradient
            grad_relu = grad_pooled[:, :, None] * (conv_out > 0)  # (B, F, d)
            # Convolution gradients
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(NUM_FILTERS):
                g = grad_relu[:, f, :]                     # (B, d)
                grad_conv_w[f, 0] = (g * x[:, :d]).sum() + L2 * conv_w[f, 0]
                grad_conv_w[f, 1] = (g * x[:, 1:d+1]).sum() + L2 * conv_w[f, 1]
                grad_conv_w[f, 2] = (g * x[:, 2:d+2]).sum() + L2 * conv_w[f, 2]
                grad_conv_b[f] = g.sum()

            grads = [grad_conv_w, grad_conv_b, grad_linear_w, grad_linear_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Write weights.bin
    # Header: magic, d, num_filters, kernel_size, num_classes
    magic = 0x314E4E43  # "CNN1" little-endian
    header = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    # Floats: mean[d], std[d], conv_w[F*K], conv_b[F], linear_w[C*F], linear_b[C]
    body = (
        mean.tobytes() +
        std.tobytes() +
        conv_w.tobytes() +
        conv_b.tobytes() +
        linear_w.tobytes() +
        linear_b.tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class index (0 or 1). */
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
    if (hd[0] != 0x314E4E43) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    size_t expected = 20 + (size_t)(d + d + F*K + F + C*F + C) * sizeof(float);
    if ((size_t)nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F * K;
    const float *linear_w = conv_b + F;
    const float *linear_b = linear_w + C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xpad[66];          // d + 2
    float conv_out[8][64];   // F x d
    float pooled[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and pad
        xpad[0] = 0.0f;
        for (int j = 0; j < d; j++) {
            xpad[j+1] = (xi[j] - mean[j]) / std[j];
        }
        xpad[d+1] = 0.0f;

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int j = 0; j < d; j++) {
                float val = xpad[j] * w[0] + xpad[j+1] * w[1] + xpad[j+2] * w[2] + b;
                conv_out[f][j] = val > 0.0f ? val : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_out[f][j];
            pooled[f] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float s = linear_b[c];
            for (int f = 0; f < F; f++) s += pooled[f] * linear_w[c * F + f];
            scores[c] = s;
        }

        // Argmax
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```