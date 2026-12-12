```hypothesis
We propose "label-conv2d": a tiny 2D convolutional network (8 filters, 3×3, padding=1, ReLU, global average pooling, linear) that exploits the 8×8 spatial structure of optdigits. It should surpass label-linear (0.9613) because convolutions capture local pixel patterns; the model is tiny (~1 KB) so inference cost should be comparable or lower. If dev accuracy ≤ 0.9613 or instructions/item exceed label-linear by >20%, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed, no tuning on the tuning split for simplicity)
F = 8          # number of filters
K = 3          # kernel size (K x K)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kh, kw, pad):
    """x: (N, C, H, W) -> (N*H*W, C*kh*kw) with zero padding."""
    N, C, H, W = x.shape
    x_pad = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='constant')
    cols = []
    for i in range(H):
        for j in range(W):
            patch = x_pad[:, :, i:i+kh, j:j+kw]
            cols.append(patch.reshape(N, -1))
    return np.concatenate(cols, axis=0)  # (N*H*W, C*kh*kw)

def col2im(cols, x_shape, kh, kw, pad):
    """Inverse of im2col for gradient wrt input."""
    N, C, H, W = x_shape
    grad_x_pad = np.zeros((N, C, H+2*pad, W+2*pad), dtype=np.float32)
    idx = 0
    for i in range(H):
        for j in range(W):
            patch_grad = cols[idx:idx+N].reshape(N, C, kh, kw)
            grad_x_pad[:, :, i:i+kh, j:j+kw] += patch_grad
            idx += N
    if pad > 0:
        return grad_x_pad[:, :, pad:-pad, pad:-pad]
    return grad_x_pad

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64, "Expected 64 bytes per record"

    # Global normalization (folded into first layer later)
    X = X_bytes.astype(np.float32)
    mu = X.mean()
    sigma = X.std() or 1.0
    X_norm = (X - mu) / sigma
    # Reshape to (N, 1, 8, 8)
    X_img = X_norm.reshape(n, 1, 8, 8)

    rng = np.random.default_rng(SEED)
    # Initialize weights
    W_conv = (rng.uniform(-1, 1, (F, 1, K, K)) * math.sqrt(6.0 / (K*K))).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_lin = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X_batch):
        """X_batch: (B, 1, 8, 8) -> logits (B, C), also returns cache for backward."""
        B = X_batch.shape[0]
        # im2col
        cols = im2col(X_batch, K, K, pad=1)  # (B*64, 9)
        # conv
        conv_out = cols @ W_conv.reshape(F, -1).T + b_conv  # (B*64, F)
        conv_out = conv_out.reshape(B, 8, 8, F).transpose(0, 3, 1, 2)  # (B, F, 8, 8)
        # ReLU
        h = np.maximum(conv_out, 0)
        # Global average pooling
        pooled = h.mean(axis=(2,3))  # (B, F)
        # Linear
        logits = pooled @ W_lin.T + b_lin  # (B, C)
        cache = (X_batch, cols, conv_out, h, pooled)
        return logits, cache

    def loss_grad(logits, y_batch):
        """Cross-entropy gradient wrt logits."""
        B = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        return probs / B  # (B, C)

    def backward(grad_logits, cache):
        X_batch, cols, conv_out, h, pooled = cache
        B = X_batch.shape[0]
        # Linear grad
        grad_W_lin = grad_logits.T @ pooled + L2 * W_lin
        grad_b_lin = grad_logits.sum(axis=0)
        grad_pooled = grad_logits @ W_lin  # (B, F)
        # Pooling grad
        grad_h = grad_pooled[:, :, None, None] / (8*8)  # (B, F, 1, 1)
        grad_h = np.broadcast_to(grad_h, h.shape)  # (B, F, 8, 8)
        # ReLU grad
        grad_conv_out = grad_h * (conv_out > 0)
        # Conv grad
        grad_conv_out_flat = grad_conv_out.transpose(0,2,3,1).reshape(B*64, F)
        grad_W_conv = grad_conv_out_flat.T @ cols + L2 * W_conv.reshape(F, -1)
        grad_W_conv = grad_W_conv.reshape(F, 1, K, K)
        grad_b_conv = grad_conv_out_flat.sum(axis=0)
        # Input grad (not needed for parameter update, but for completeness if we had more layers)
        # grad_cols = grad_conv_out_flat @ W_conv.reshape(F, -1)  # (B*64, 9)
        # grad_X = col2im(grad_cols, X_batch.shape, K, K, pad=1)
        return [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X_img[idx]
            y_batch = y[idx]
            logits, cache = forward(x_batch)
            grad_logits = loss_grad(logits, y_batch)
            grads = backward(grad_logits, cache)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Fold global normalization into first layer weights and bias
    # conv(X_norm) = conv((X - mu)/sigma) = conv(X)/sigma - (mu/sigma) * sum(W_conv) per filter
    W_conv_folded = W_conv / sigma
    sum_w = W_conv.reshape(F, -1).sum(axis=1)  # (F,)
    b_conv_folded = b_conv - (mu / sigma) * sum_w

    # Export weights
    # Header: magic, F, K, C, H, W, pad (all int32)
    header = struct.pack("<7i", 0x434E5631, F, K, C, 8, 8, 1)
    # Floats: W_conv_folded (F*K*K), b_conv_folded (F), W_lin (C*F), b_lin (C)
    floats = np.concatenate([
        W_conv_folded.ravel(),
        b_conv_folded,
        W_lin.ravel(),
        b_lin
    ]).astype("<f4")
    out = header + floats.tobytes()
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
    if (nw < 28 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], K = hd[2], C = hd[3], H = hd[4], W = hd[5], pad = hd[6];
    if (F <= 0 || K != 3 || C <= 0 || C > 256 || H != 8 || W != 8 || pad != 1) {
        fprintf(stderr, "bad header values\n"); return 3;
    }
    long expected_floats = (long)F * K * K + F + (long)C * F + C;
    if (nw != 28 + expected_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *weights = (const float *)(hd + 7);
    const float *W_conv = weights;
    const float *b_conv = W_conv + (long)F * K * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * F * 8 * 8);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convolution with padding=1, stride=1, input 8x8, kernel 3x3 -> output 8x8
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * 9;
            float b = b_conv[f];
            for (int oy = 0; oy < 8; oy++) {
                for (int ox = 0; ox < 8; ox++) {
                    float sum = b;
                    for (int ky = 0; ky < 3; ky++) {
                        int iy = oy + ky - 1;
                        for (int kx = 0; kx < 3; kx++) {
                            int ix = ox + kx - 1;
                            float val = 0.0f;
                            if (iy >= 0 && iy < 8 && ix >= 0 && ix < 8) {
                                val = (float)xi[iy * 8 + ix];
                            }
                            sum += val * wf[ky * 3 + kx];
                        }
                    }
                    conv_out[f * 64 + oy * 8 + ox] = sum > 0.0f ? sum : 0.0f; // ReLU
                }
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int p = 0; p < 64; p++) sum += conv_out[f * 64 + p];
            pooled[f] = sum / 64.0f;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_lin[c * F + f];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    free(hd);
    return 0;
}
```