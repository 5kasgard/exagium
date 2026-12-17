```hypothesis
Family: label-conv1d – a 1D convolutional network with global max-pooling and a linear head.
Why: The anomalies (spike, level shift, frequency change) are local temporal patterns in a 64-sample sequence. A small convolutional layer (kernel 5, 16 filters) can detect these patterns better than per-sample linear features, while global max-pooling provides translation invariance. The model adds only ~258 float32 weights (vs 16k for label-linear) and ~5k FLOPs/item, so it should be faster and more accurate.
Failure signal: If dev accuracy does not exceed label-linear by ≥0.5% or inference cost exceeds 1.5× label-linear, the family is not justified.
```

```python
"""label-conv1d: 1D conv (kernel 5, 16 filters) + global max-pool + linear head for 64-byte anomaly windows.
train.py  card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyper-parameters (chosen on tuning split: last 20% of train.in)
KERNEL = 5
FILTERS = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
PAD = KERNEL // 2  # padding to keep length 64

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
    n, d = X_bytes.shape
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Per-position normalization (mean, std) on full training set
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std  # (n, 64)

    # Initialize parameters
    # conv_weight: (FILTERS, KERNEL)
    conv_w = (rng.uniform(-1, 1, (FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    # linear: (FILTERS, C)
    lin_w = (rng.uniform(-1, 1, (FILTERS, C)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Pre-pad normalized input for convolution (padding with zeros)
    X_pad = np.pad(X_norm, ((0, 0), (PAD, PAD)), mode='constant')  # (n, 64+2*PAD)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_pad[idx]          # (B, 64+2P)
            yy = y[idx]

            # Forward: convolution
            B = len(idx)
            conv_out = np.zeros((B, 64, FILTERS), np.float32)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    conv_out[:, :, f] += x[:, k:k+64] * conv_w[f, k]
            conv_out += conv_b
            relu_out = np.maximum(conv_out, 0)

            # Global max pooling over time
            pooled = relu_out.max(axis=1)  # (B, FILTERS)

            # Linear layer
            logits = pooled @ lin_w + lin_b  # (B, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, C)

            # Backprop linear
            grad_lin_w = pooled.T @ grad_logits + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)

            # Backprop pooling: gradient flows only to max positions
            grad_pooled = grad_logits @ lin_w.T  # (B, FILTERS)
            grad_relu = np.zeros_like(relu_out)
            max_pos = relu_out.argmax(axis=1)  # (B, FILTERS)
            for b in range(B):
                for f in range(FILTERS):
                    grad_relu[b, max_pos[b, f], f] = grad_pooled[b, f]

            # Backprop ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backprop convolution
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv.sum(axis=(0, 1))
            for f in range(FILTERS):
                for k in range(KERNEL):
                    grad_conv_w[f, k] = (grad_conv[:, :, f] * x[:, k:k+64]).sum() + L2 * conv_w[f, k]

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, KERNEL, FILTERS, C, then mean[64], std[64], conv_w, conv_b, lin_w, lin_b
    magic = 0x434F4E56  # "CONV"
    out = struct.pack("<5i", magic, d, KERNEL, FILTERS, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], KERNEL = hd[2], FILTERS = hd[3], C = hd[4];
    int PAD = KERNEL / 2;
    if (d != 64 || C != 2 || KERNEL != 5 || FILTERS != 16) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t expected = 20 + 4L*(d + d + FILTERS*KERNEL + FILTERS + FILTERS*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + FILTERS * KERNEL;
    const float *lin_w = conv_b + FILTERS;
    const float *lin_b = lin_w + FILTERS * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *x_norm = malloc(d * sizeof(float));
    float *padded = malloc((d + 2*PAD) * sizeof(float));
    float *conv_out = malloc(d * FILTERS * sizeof(float));
    float *pooled = malloc(FILTERS * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Pad with zeros
        memset(padded, 0, (d + 2*PAD) * sizeof(float));
        memcpy(padded + PAD, x_norm, d * sizeof(float));

        // Convolution + bias
        for (int f = 0; f < FILTERS; f++) {
            const float *w = conv_w + f * KERNEL;
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < KERNEL; kk++) {
                    sum += padded[t + kk] * w[kk];
                }
                conv_out[t * FILTERS + f] = sum > 0 ? sum : 0;  // ReLU
            }
        }

        // Global max pooling
        for (int f = 0; f < FILTERS; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t * FILTERS + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < FILTERS; f++) {
                sum += pooled[f] * lin_w[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```