```hypothesis
Family: label-cnn1d (1D convolution + global pooling + linear head).
Why: The input is a 64-sample time series where anomalies are local (spike, level shift, frequency change). A small 1D CNN with kernel size 5 can detect these local patterns, and global average pooling gives translation invariance. With only 8 filters the model stays tiny (≈70 params) so inference is fast and memory-light. If dev accuracy does not exceed label-linear by ≥1% absolute, the family does not justify its complexity.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(8 filters, kernel=5, padding='same') -> ReLU
             -> GlobalAvgPool -> Dense(2) -> Softmax.
Training: Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)), seed=1.
Export: magic=0x434E4E31, d=64, C=2, K=5, F=8; then float32 arrays in order:
        pos_mean[d], pos_std[d], conv_W[F][K], conv_b[F], dense_W[F][C], dense_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
F = 8          # number of filters
K = 5          # kernel size
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
SEED = 1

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
    assert d == 64
    C = card["classes"]
    assert C == 2

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Per-position normalization (using training set)
    rng = np.random.default_rng(SEED)
    pos_mean = X_bytes.mean(axis=0).astype(np.float32)
    pos_std  = X_bytes.std(axis=0).astype(np.float32)
    pos_std[pos_std == 0] = 1.0
    X = (X_bytes.astype(np.float32) - pos_mean) / pos_std   # (n, d)

    # Initialize weights
    # Conv: F filters, each has K weights (1 input channel)
    conv_W = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    # Dense: F -> C
    dense_W = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    dense_b = np.zeros(C, dtype=np.float32)

    params = [conv_W, conv_b, dense_W, dense_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute indices for convolution (valid padding? We'll use same padding: output length = d)
    # For same padding with kernel K, we need pad = (K-1)//2 on each side.
    pad = (K - 1) // 2
    # We'll implement convolution by sliding over padded input.
    # For speed, we can precompute the indices of the kernel for each output position.
    # But with small d=64, we can just do loops in Python (vectorized over batch and filters).
    # We'll write a forward function that returns logits and also caches for backward.

    def forward(X_batch):
        # X_batch: (b, d)
        b = X_batch.shape[0]
        # Pad
        X_pad = np.pad(X_batch, ((0,0), (pad, pad)), mode='constant')  # (b, d+2*pad)
        # Convolution: for each filter, slide kernel
        # We'll use im2col style: (b, d, K) -> (b*d, K) then matmul with conv_W.T (K, F) -> (b*d, F) -> (b, d, F)
        # But for simplicity and small size, we can do einsum.
        # Actually, let's do: conv_out = np.zeros((b, d, F))
        # for f in range(F): conv_out[:,:,f] = np.dot(X_pad[:, None, :]? No.
        # Better: use stride_tricks for im2col.
        from numpy.lib.stride_tricks import sliding_window_view
        windows = sliding_window_view(X_pad, K, axis=1)  # (b, d, K)
        conv_out = np.einsum('bdk,fk->bdf', windows, conv_W) + conv_b  # (b, d, F)
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global average pooling over time (axis=1)
        gap = relu_out.mean(axis=1)  # (b, F)
        # Dense
        logits = gap @ dense_W + dense_b  # (b, C)
        # Cache for backward
        cache = (X_batch, X_pad, windows, conv_out, relu_out, gap)
        return logits, cache

    def backward(cache, grad_logits):
        X_batch, X_pad, windows, conv_out, relu_out, gap = cache
        b = X_batch.shape[0]
        # Dense grad
        grad_dense_W = gap.T @ grad_logits  # (F, C)
        grad_dense_b = grad_logits.sum(axis=0)  # (C,)
        grad_gap = grad_logits @ dense_W.T  # (b, F)
        # Global average pooling grad: divide by d
        grad_relu = grad_gap[:, None, :] / d  # (b, 1, F) -> broadcast to (b, d, F)
        # ReLU grad
        grad_conv = grad_relu * (conv_out > 0)  # (b, d, F)
        # Conv grad
        # conv_W grad: sum over batch and time of windows * grad_conv
        # windows: (b, d, K), grad_conv: (b, d, F) -> grad_conv_W: (F, K)
        grad_conv_W = np.einsum('bdk,bdf->fk', windows, grad_conv)
        grad_conv_b = grad_conv.sum(axis=(0,1))  # (F,)
        # Input grad (not needed for X_batch since it's normalized input, but we need for completeness? No, we stop at X_batch)
        # We don't need to backprop through normalization because we treat normalized X as input.
        # However, we do have L2 regularization on weights.
        grads = [grad_conv_W, grad_conv_b, grad_dense_W, grad_dense_b]
        return grads

    # Training loop
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            X_batch = X[idx]
            y_batch = y[idx]
            logits, cache = forward(X_batch)
            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(y_batch)), y_batch] -= 1.0
            grad_logits = probs / len(y_batch)  # (b, C)
            grads = backward(cache, grad_logits)
            # Add L2 regularization
            for i, p in enumerate(params):
                grads[i] += L2 * p
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    conv_W, conv_b, dense_W, dense_b = params
    # Validate shapes
    assert conv_W.shape == (F, K)
    assert conv_b.shape == (F,)
    assert dense_W.shape == (F, C)
    assert dense_b.shape == (C,)
    assert pos_mean.shape == (d,)
    assert pos_std.shape == (d,)

    # Pack: magic, d, C, K, F (all int32)
    header = struct.pack("<5i", 0x434E4E31, d, C, K, F)
    # Then float32 arrays in order:
    body = b""
    body += pos_mean.astype("<f4").tobytes()
    body += pos_std.astype("<f4").tobytes()
    body += conv_W.astype("<f4").tobytes()
    body += conv_b.astype("<f4").tobytes()
    body += dense_W.astype("<f4").tobytes()
    body += dense_b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d, C, K, F
 *   float32 pos_mean[d], pos_std[d]
 *   float32 conv_W[F][K], conv_b[F], dense_W[F][C], dense_b[C]
 * Convolution: same padding (pad = (K-1)/2), ReLU, global avg pool, dense, argmax. */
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
    int d = hd[1], C = hd[2], K = hd[3], F = hd[4];
    if (d != 64 || C != 2 || K != 5 || F != 8) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    int pad = (K - 1) / 2;
    long expected = 20 + 4L * (d + d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *pos_mean = (const float *)(hd + 5);
    const float *pos_std  = pos_mean + d;
    const float *conv_W   = pos_std + d;
    const float *conv_b   = conv_W + F * K;
    const float *dense_W  = conv_b + F;
    const float *dense_b  = dense_W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *padded = malloc((d + 2*pad) * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *gap = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and pad
        for (int j = 0; j < d; j++) {
            float val = (xi[j] - pos_mean[j]) / pos_std[j];
            padded[j + pad] = val;
        }
        // Left and right padding (zeros)
        for (int j = 0; j < pad; j++) {
            padded[j] = 0.0f;
            padded[d + pad + j] = 0.0f;
        }

        // Convolution + ReLU
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += padded[t + kk] * conv_W[f * K + kk];
                }
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[t * F + f];
            gap[f] = sum / d;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) sum += gap[f] * dense_W[f * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(padded); free(conv_out); free(gap); free(logits);
    return 0;
}
```