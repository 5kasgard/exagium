```hypothesis
The anomaly task contains local temporal patterns (spikes, level shifts, frequency changes) that a linear per-position model cannot capture well. A tiny 1D CNN with shared filters and global max pooling can detect these local anomalies regardless of position, while adding only a few hundred parameters and minimal inference cost. If dev accuracy does not exceed label-linear by at least 0.5%, the family is not justified.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameters
F = 16          # number of convolutional filters
K = 3           # kernel size
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30
SEED = 1

MAGIC = 0x434F4E56  # "CONV"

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
    assert C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Per-position normalization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = (X.astype(np.float32) - mean) / std   # (n, d)

    # Initialize weights
    # Conv: (F, K) for weights, (F,) for bias
    fan_in = K
    conv_w = rng.normal(0, math.sqrt(2.0 / fan_in), size=(F, K)).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    # Linear: (C, F) for weights, (C,) for bias
    fan_in_lin = F
    lin_w = rng.normal(0, math.sqrt(2.0 / fan_in_lin), size=(C, F)).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute indices for im2col? We'll just loop over batches and positions.
    # For speed, we can precompute the normalized input as (n, d)
    # Convolution forward: for each sample, for each filter, for each position, dot product of kernel with input window.
    # We'll implement a simple vectorized convolution using stride tricks? But n=4000, d=64, F=16, K=3 -> loops are fine.

    def conv_forward(Z_batch):
        # Z_batch: (b, d)
        b = Z_batch.shape[0]
        out = np.zeros((b, d, F), dtype=np.float32)
        for f in range(F):
            w = conv_w[f]
            bias = conv_b[f]
            # valid convolution with padding='same' -> pad by (K//2) on both sides
            pad = K // 2
            Z_pad = np.pad(Z_batch, ((0,0), (pad, pad)), mode='constant')
            for i in range(d):
                out[:, i, f] = np.dot(Z_pad[:, i:i+K], w) + bias
        return out  # (b, d, F)

    def relu(x):
        return np.maximum(x, 0)

    def global_max_pool(x):
        # x: (b, d, F) -> (b, F)
        return x.max(axis=1)

    def linear_forward(x):
        # x: (b, F)
        return x @ lin_w.T + lin_b  # (b, C)

    def softmax_cross_entropy_grad(logits, y_batch):
        # logits: (b, C), y_batch: (b,)
        b = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(b), y_batch] -= 1.0
        return probs / b  # (b, C)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z_batch = Z[idx]
            y_batch = y[idx]
            b = len(idx)

            # Forward
            conv_out = conv_forward(z_batch)          # (b, d, F)
            relu_out = relu(conv_out)                 # (b, d, F)
            pooled = global_max_pool(relu_out)        # (b, F)
            logits = linear_forward(pooled)           # (b, C)

            # Backward
            grad_logits = softmax_cross_entropy_grad(logits, y_batch)  # (b, C)

            # Linear grad
            grad_lin_w = grad_logits.T @ pooled + L2 * lin_w  # (C, F)
            grad_lin_b = grad_logits.sum(axis=0)              # (C,)

            # Pooling grad: (b, F) -> (b, d, F) by broadcasting max positions
            grad_pool = grad_logits @ lin_w                   # (b, F)
            # Find max positions per sample per filter
            max_pos = np.argmax(relu_out, axis=1)            # (b, F)
            grad_relu = np.zeros_like(relu_out)
            for i in range(b):
                for f in range(F):
                    grad_relu[i, max_pos[i, f], f] = grad_pool[i, f]

            # ReLU grad
            grad_conv = grad_relu * (conv_out > 0)

            # Conv grad
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            pad = K // 2
            Z_pad = np.pad(z_batch, ((0,0), (pad, pad)), mode='constant')
            for f in range(F):
                for i in range(d):
                    window = Z_pad[:, i:i+K]   # (b, K)
                    grad_conv_w[f] += (grad_conv[:, i, f][:, None] * window).sum(axis=0)
                grad_conv_b[f] = grad_conv[:, :, f].sum()
            grad_conv_w += L2 * conv_w

            # Adam update
            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # header: magic, d, F, K, C (5 int32)
    header = struct.pack("<5i", MAGIC, d, F, K, C)
    # mean[d], std[d] (float32)
    body = mean.tobytes() + std.tobytes()
    # conv_w[F*K], conv_b[F], lin_w[C*F], lin_b[C]
    body += conv_w.tobytes() + conv_b.tobytes() + lin_w.tobytes() + lin_b.tobytes()
    open(sys.argv[4], "wb").write(header + body)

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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (C != 2 || d != 64 || K != 3 || F <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }

    // Expected size: header(20) + mean[d] + std[d] + conv_w[F*K] + conv_b[F] + lin_w[C*F] + lin_b[C]
    long expected = 20 + 4L * (2L*d + F*K + F + C*F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float *conv_out = (float *)malloc(d * F * sizeof(float));
    float *relu_out = (float *)malloc(d * F * sizeof(float));
    float *pooled = (float *)malloc(F * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        float norm[64];
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float bias = conv_b[f];
            for (int j = 0; j < d; j++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    float val = (idx >= 0 && idx < d) ? norm[idx] : 0.0f;
                    sum += val * w[kk];
                }
                conv_out[j * F + f] = sum;
                relu_out[j * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int j = 0; j < d; j++) {
                float v = relu_out[j * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * lin_w[c * F + f];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }

    free(conv_out); free(relu_out); free(pooled); free(logits);
    return 0;
}
```