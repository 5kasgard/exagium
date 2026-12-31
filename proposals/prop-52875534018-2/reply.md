```hypothesis
We propose a tiny 1D CNN (label-tinycnn) with one convolutional layer (8 filters, kernel 5), global max pooling, and a dense layer. It exploits local temporal patterns (spikes, level shifts, frequency changes) with minimal parameters (~200) and low inference cost (~3k ops). It should beat linear models on this signal task. If dev accuracy is below 0.97, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
OUT_CHANNELS = 8
KERNEL_SIZE = 5
PADDING = 2  # keep length 64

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
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Per-position normalization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = (X.astype(np.float32) - mean) / std  # (n, 64)

    # Model parameters
    # conv_weight: (out_channels, in_channels, kernel_size) -> (8, 1, 5)
    # conv_bias: (out_channels,)
    # dense_weight: (C, out_channels) -> (2, 8)
    # dense_bias: (C,)
    fan_in = KERNEL_SIZE
    conv_w = (rng.normal(0, math.sqrt(2.0 / fan_in), (OUT_CHANNELS, 1, KERNEL_SIZE))).astype(np.float32)
    conv_b = np.zeros(OUT_CHANNELS, np.float32)
    dense_w = (rng.normal(0, math.sqrt(2.0 / OUT_CHANNELS), (C, OUT_CHANNELS))).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute indices for im2col? We'll just loop over batches and use simple convolution.
    # Since kernel size is small, we can do direct convolution.
    def forward_batch(x_batch):
        # x_batch: (B, 64)
        B = x_batch.shape[0]
        # Convolution with padding
        # Output: (B, OUT_CHANNELS, 64)
        conv_out = np.zeros((B, OUT_CHANNELS, 64), np.float32)
        for oc in range(OUT_CHANNELS):
            w = conv_w[oc, 0]  # (5,)
            b = conv_b[oc]
            for i in range(64):
                # padded input indices: i-2 .. i+2
                total = b
                for k in range(KERNEL_SIZE):
                    idx = i - PADDING + k
                    if 0 <= idx < 64:
                        total += x_batch[:, idx] * w[k]
                conv_out[:, oc, i] = total
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global max pooling over time -> (B, OUT_CHANNELS)
        pooled = relu_out.max(axis=2)
        # Dense
        logits = pooled @ dense_w.T + dense_b  # (B, C)
        return logits, pooled, relu_out, conv_out

    def loss_and_grad(logits, y_batch):
        B = logits.shape[0]
        # Softmax + cross-entropy
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        # Gradient of loss w.r.t logits
        grad_logits = probs.copy()
        grad_logits[np.arange(B), y_batch] -= 1.0
        grad_logits /= B
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        return loss, grad_logits

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X_norm[idx]
            y_batch = y[idx]
            B = len(idx)

            logits, pooled, relu_out, conv_out = forward_batch(x_batch)
            loss, grad_logits = loss_and_grad(logits, y_batch)

            # Backprop
            # Dense gradients
            grad_dense_w = grad_logits.T @ pooled + L2 * dense_w
            grad_dense_b = grad_logits.sum(axis=0)
            # Grad pooled
            grad_pooled = grad_logits @ dense_w

            # Max pooling gradient: route gradient to max positions
            grad_relu = np.zeros_like(relu_out)
            for b in range(B):
                for oc in range(OUT_CHANNELS):
                    max_pos = np.argmax(relu_out[b, oc])
                    grad_relu[b, oc, max_pos] = grad_pooled[b, oc]

            # ReLU gradient
            grad_conv = grad_relu * (conv_out > 0)

            # Convolution gradients
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for oc in range(OUT_CHANNELS):
                grad_conv_b[oc] = grad_conv[:, oc].sum()
                for k in range(KERNEL_SIZE):
                    # For each kernel position, accumulate x * grad_conv
                    total = 0.0
                    for b in range(B):
                        for i in range(64):
                            idx_in = i - PADDING + k
                            if 0 <= idx_in < 64:
                                total += x_batch[b, idx_in] * grad_conv[b, oc, i]
                    grad_conv_w[oc, 0, k] = total + L2 * conv_w[oc, 0, k]

            grads = [grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    # Magic: 0x434E4954 ("TINC" little-endian? Actually 'C','N','I','T' -> 0x54494E43)
    magic = 0x54494E43
    header = struct.pack("<5i", magic, d, OUT_CHANNELS, KERNEL_SIZE, C)
    # Mean and std (each 64 floats)
    body = header + mean.tobytes() + std.tobytes()
    # Conv weight: (8,1,5) -> flatten as 8*5 floats
    body += conv_w.reshape(-1).astype("<f4").tobytes()
    body += conv_b.astype("<f4").tobytes()
    body += dense_w.reshape(-1).astype("<f4").tobytes()
    body += dense_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(body)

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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x54494E43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], OC = hd[2], KS = hd[3], C = hd[4];
    if (d != 64 || OC != 8 || KS != 5 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    // Expected weight size: header(20) + mean(64*4) + std(64*4) + conv_w(8*5*4) + conv_b(8*4) + dense_w(2*8*4) + dense_b(2*4)
    long expected = 20 + 64*4*2 + 8*5*4 + 8*4 + 2*8*4 + 2*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 20);
    const float *std = mean + 64;
    const float *conv_w = std + 64;
    const float *conv_b = conv_w + 8*5;
    const float *dense_w = conv_b + 8;
    const float *dense_b = dense_w + 2*8;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float x_norm[64];
    float conv_out[8][64];
    float relu_out[8][64];
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution + ReLU
        for (int oc = 0; oc < OC; oc++) {
            const float *w = conv_w + oc * KS;
            float b = conv_b[oc];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < KS; kk++) {
                    int idx = t - 2 + kk; // PADDING=2
                    if (idx >= 0 && idx < d) {
                        sum += x_norm[idx] * w[kk];
                    }
                }
                conv_out[oc][t] = sum;
                relu_out[oc][t] = sum > 0 ? sum : 0;
            }
        }

        // Global max pooling
        for (int oc = 0; oc < OC; oc++) {
            float mx = relu_out[oc][0];
            for (int t = 1; t < d; t++) if (relu_out[oc][t] > mx) mx = relu_out[oc][t];
            pooled[oc] = mx;
        }

        // Dense layer
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int oc = 0; oc < OC; oc++) {
                sum += pooled[oc] * dense_w[c * OC + oc];
            }
            logits[c] = sum;
        }

        // Argmax (no need for softmax)
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```