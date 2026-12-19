```hypothesis
Family: label-cnn1d (1D convolution + global average pooling + linear).
Why: The anomalies are local (spikes) or spectral (frequency shifts) in a 64-sample sinusoid; a tiny CNN with kernel=3 captures local shape changes better than a per-position linear model. With 8 filters the model has ~60 parameters, trains fast, and inference is a few thousand FLOPs.
Failure signal: Dev accuracy ≤ label-linear (≈0.95) or instructions/item ≥ 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN (8 filters, kernel=3, ReLU, global avg pool, linear) for 64-byte anomaly windows.
train.py card.json train.in train.key weights.bin  (deterministic, seed=1, numpy only)"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
NUM_FILTERS = 8
KERNEL_SIZE = 3
PADDING = 1  # same padding -> output length = 64
C = 2  # classes
D = 64  # input length (fixed by card)

rng = np.random.default_rng(SEED)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(X, means, stds):
    # X: (n, D) uint8 -> (n, D) float32 normalized
    return ((X.astype(np.float32) - means) / stds).astype(np.float32)


def conv1d_forward(x, W, b):
    # x: (n, D) normalized, W: (F, K), b: (F,)
    n, D = x.shape
    F, K = W.shape
    pad = PADDING
    out_len = D
    out = np.zeros((n, F, out_len), dtype=np.float32)
    for f in range(F):
        for k in range(K):
            idx = k - pad
            if idx < 0:
                src = x[:, :out_len + idx]
                dst = out[:, f, -idx:]
            elif idx > 0:
                src = x[:, idx:]
                dst = out[:, f, :out_len - idx]
            else:
                src = x
                dst = out[:, f, :]
            dst += src * W[f, k]
        out[:, f, :] += b[f]
    return np.maximum(out, 0)  # ReLU


def conv1d_backward(grad_out, x, W):
    # grad_out: (n, F, D) after ReLU (already masked)
    # returns grad_x (n, D), grad_W (F, K), grad_b (F,)
    n, D = x.shape
    F, K = W.shape
    pad = PADDING
    grad_x = np.zeros_like(x)
    grad_W = np.zeros_like(W)
    grad_b = grad_out.sum(axis=(0, 2))
    for f in range(F):
        for k in range(K):
            idx = k - pad
            if idx < 0:
                grad_W[f, k] = (grad_out[:, f, -idx:] * x[:, :D + idx]).sum()
                grad_x[:, :D + idx] += grad_out[:, f, -idx:] * W[f, k]
            elif idx > 0:
                grad_W[f, k] = (grad_out[:, f, :D - idx] * x[:, idx:]).sum()
                grad_x[:, idx:] += grad_out[:, f, :D - idx] * W[f, k]
            else:
                grad_W[f, k] = (grad_out[:, f, :] * x).sum()
                grad_x += grad_out[:, f, :] * W[f, k]
    return grad_x, grad_W, grad_b


def linear_forward(x, W, b):
    # x: (n, F), W: (F, C), b: (C,)
    return x @ W + b


def linear_backward(grad_out, x, W):
    # grad_out: (n, C)
    grad_x = grad_out @ W.T
    grad_W = x.T @ grad_out
    grad_b = grad_out.sum(axis=0)
    return grad_x, grad_W, grad_b


def softmax_cross_entropy_grad(logits, y):
    # logits: (n, C), y: (n,) int
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return (probs / n).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D
    assert card["classes"] == C

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Compute per-position mean/std on full training set
    means = X_bytes.mean(axis=0).astype(np.float32)
    stds = X_bytes.std(axis=0).astype(np.float32)
    stds[stds == 0] = 1.0

    X = normalize(X_bytes, means, stds)  # (n, D)

    # Initialize parameters
    W_conv = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    W_lin = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (b, D)
            yy = y[idx]         # (b,)

            # Forward
            h = conv1d_forward(x, W_conv, b_conv)          # (b, F, D)
            pooled = h.mean(axis=2)                        # (b, F)
            logits = linear_forward(pooled, W_lin, b_lin)  # (b, C)

            # Loss gradient
            g = softmax_cross_entropy_grad(logits, yy)     # (b, C)

            # Backward linear
            g_pooled, grad_W_lin, grad_b_lin = linear_backward(g, pooled, W_lin)
            grad_W_lin += L2 * W_lin

            # Backward conv (through pooling)
            bsize, F, D_out = h.shape
            g_h = np.zeros_like(h)
            for f in range(F):
                g_h[:, f, :] = g_pooled[:, f][:, None] / D_out
            g_h[h == 0] = 0  # ReLU mask

            g_x, grad_W_conv, grad_b_conv = conv1d_backward(g_h, x, W_conv)
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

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
    # Magic: 0x434E4E31 ('CNN1')
    header = struct.pack("<5i", 0x434E4E31, D, NUM_FILTERS, KERNEL_SIZE, C)
    blob = header
    blob += means.astype("<f4").tobytes()
    blob += stds.astype("<f4").tobytes()
    blob += W_conv.astype("<f4").tobytes()
    blob += b_conv.astype("<f4").tobytes()
    blob += W_lin.astype("<f4").tobytes()
    blob += b_lin.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(blob)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    int D = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (D != 64 || C != 2 || F <= 0 || K != 3) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = 2L * D + F * K + F + F * C + C;
    if (nw != 20 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *means = (const float *)(hd + 5);
    const float *stds = means + D;
    const float *W_conv = stds + D;
    const float *b_conv = W_conv + F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(D * sizeof(float));
    float *conv_out = malloc(F * D * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }

        // Normalize
        for (int j = 0; j < D; j++) {
            norm[j] = (xi[j] - means[j]) / stds[j];
        }

        // Conv1D + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = W_conv + f * K;
            float bias = b_conv[f];
            for (int p = 0; p < D; p++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    int idx = p + kk - 1; // padding=1
                    if (idx >= 0 && idx < D) sum += norm[idx] * w[kk];
                }
                conv_out[f * D + p] = sum > 0 ? sum : 0;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int p = 0; p < D; p++) sum += conv_out[f * D + p];
            pooled[f] = sum / D;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_lin[f * C + c];
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```