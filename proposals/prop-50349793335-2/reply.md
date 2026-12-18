```hypothesis
Family: label-conv1d. A tiny 1D convolution (8 filters, kernel 3) captures local temporal patterns (spikes, level shifts, frequency changes) that a per-position linear model misses. Global average pooling yields a fixed-size representation for a final linear layer. Expect higher dev accuracy than label-linear at similar CPU cost (≈500 ops/item). Failure if dev accuracy ≤ label-linear or instructions/item > 2× label-linear.
```
```python
"""label-conv1d: 1D convolution + global average pooling + linear for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic, d, C, num_filters, kernel_size, per-position mean/std, conv weights/bias, linear weights/bias."""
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
KERNEL_SIZE = 3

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
    assert d == 64 and C == 2 and NUM_FILTERS == 8 and KERNEL_SIZE == 3

    rng = np.random.default_rng(SEED)

    # Per-position normalization (z-score)
    means = X_bytes.mean(axis=0).astype(np.float32)
    stds = X_bytes.std(axis=0).astype(np.float32)
    stds[stds == 0] = 1.0
    X = (X_bytes.astype(np.float32) - means) / stds  # (n, d)

    n = X.shape[0]

    # Model parameters
    # Conv: (num_filters, kernel_size)
    fan_in_conv = KERNEL_SIZE
    W_conv = (rng.normal(0, math.sqrt(2.0 / fan_in_conv), (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32))
    b_conv = np.zeros(NUM_FILTERS, dtype=np.float32)
    # Linear: (num_filters, C)
    fan_in_lin = NUM_FILTERS
    W_lin = (rng.normal(0, math.sqrt(2.0 / fan_in_lin), (NUM_FILTERS, C)).astype(np.float32))
    b_lin = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute im2col indices for convolution (padding=1, stride=1)
    # For each output position (0..d-1), we need kernel_size input indices (with -1 for padding)
    # We'll implement convolution via loop for simplicity (d=64 small)
    def conv_forward(x):  # x: (batch, d)
        batch = x.shape[0]
        out = np.zeros((batch, d, NUM_FILTERS), dtype=np.float32)
        for f in range(NUM_FILTERS):
            for pos in range(d):
                acc = b_conv[f]
                for k in range(KERNEL_SIZE):
                    idx = pos + k - 1  # padding=1
                    if 0 <= idx < d:
                        acc += x[:, idx] * W_conv[f, k]
                out[:, pos, f] = acc
        return out  # (batch, d, NUM_FILTERS)

    def global_avg_pool(x):  # x: (batch, d, NUM_FILTERS)
        return x.mean(axis=1)  # (batch, NUM_FILTERS)

    def linear_forward(x):  # x: (batch, NUM_FILTERS)
        return x @ W_lin + b_lin  # (batch, C)

    def softmax_cross_entropy(logits, y):  # logits (batch, C), y (batch,)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
        grad = probs.copy()
        grad[np.arange(len(y)), y] -= 1.0
        grad /= len(y)
        return loss, grad  # grad: (batch, C)

    # Training loop
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]
            y_batch = y[idx]

            # Forward
            conv_out = conv_forward(x_batch)          # (B, d, F)
            relu_out = np.maximum(conv_out, 0)        # ReLU
            pooled = global_avg_pool(relu_out)        # (B, F)
            logits = linear_forward(pooled)           # (B, C)
            loss, grad_logits = softmax_cross_entropy(logits, y_batch)

            # Backward
            # Linear
            grad_W_lin = pooled.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_lin.T       # (B, F)

            # Global avg pool (gradient distributed equally)
            grad_relu = grad_pooled[:, None, :] / d   # (B, d, F)

            # ReLU
            grad_conv = grad_relu * (conv_out > 0)    # (B, d, F)

            # Convolution
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            # For each filter and kernel position
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    # input index for each output position
                    idx_in = np.arange(d) + k - 1
                    valid = (idx_in >= 0) & (idx_in < d)
                    if valid.any():
                        x_valid = x_batch[:, idx_in[valid]]  # (B, valid_count)
                        g_valid = grad_conv[:, valid, f]     # (B, valid_count)
                        grad_W_conv[f, k] = (x_valid * g_valid).sum() + L2 * W_conv[f, k]
                grad_b_conv[f] = grad_conv[:, :, f].sum()

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Magic: 0x434F4E31 ("CON1")
    magic = 0x434F4E31
    header = struct.pack("<5i", magic, d, C, NUM_FILTERS, KERNEL_SIZE)
    body = (
        means.astype("<f4").tobytes() +
        stds.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_lin.astype("<f4").tobytes() +
        b_lin.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0/1).
 * Weights format: magic(0x434F4E31), d, C, num_filters, kernel_size,
 *   mean[d], std[d], W_conv[F][K], b_conv[F], W_lin[F][C], b_lin[C] (all float32). */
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
    int32_t *hdr = (int32_t *)wb;
    if (nw < 20 || hdr[0] != 0x434F4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdr[1], C = hdr[2], F = hdr[3], K = hdr[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 + (size_t)(d + d + F*K + F + F*C + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hdr + 5);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *W_conv = ptr; ptr += F * K;
    const float *b_conv = ptr; ptr += F;
    const float *W_lin  = ptr; ptr += F * C;
    const float *b_lin  = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = (float *)malloc(d * F * sizeof(float));
    float *pooled   = (float *)malloc(F * sizeof(float));
    float *logits   = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input
        float x_norm[64];
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            for (int p = 0; p < d; p++) {
                float acc = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = p + kk - 1;
                    if (idx >= 0 && idx < d) {
                        acc += x_norm[idx] * W_conv[f * K + kk];
                    }
                }
                conv_out[p * F + f] = acc > 0 ? acc : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int p = 0; p < d; p++) sum += conv_out[p * F + f];
            pooled[f] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float acc = b_lin[c];
            for (int f = 0; f < F; f++) acc += pooled[f] * W_lin[f * C + c];
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(conv_out); free(pooled); free(logits);
    return 0;
}
```