```hypothesis
We propose a small convolutional neural network family "label-cnn" for optdigits. The 8x8 digit images have spatial structure that convolutions can exploit, potentially achieving higher accuracy than linear models with similar or lower inference cost due to few parameters (16 3x3 filters + global average pooling + linear). If dev accuracy does not exceed label-linear (0.9613) or inference cost exceeds label-linear (5058 Ir/item), the hypothesis fails.
```

```python
"""label-cnn: tiny CNN for 8x8 digit images (16 3x3 filters, global average pooling, linear).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
NUM_FILTERS = 16
FILTER_SIZE = 3
PADDING = 1  # keep 8x8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, kh, kw, pad):
    """x: (N, C, H, W) -> (N, C*kh*kw, H_out*W_out)"""
    N, C, H, W = x.shape
    H_out = H + 2 * pad - kh + 1
    W_out = W + 2 * pad - kw + 1
    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(x_pad, (kh, kw), axis=(2, 3))
    # cols shape: (N, C, H_out, W_out, kh, kw)
    cols = cols.transpose(0, 2, 3, 1, 4, 5).reshape(N, H_out * W_out, C * kh * kw)
    return cols.transpose(0, 2, 1)  # (N, C*kh*kw, H_out*W_out)


def col2im(cols, x_shape, kh, kw, pad):
    """cols: (N, C*kh*kw, H_out*W_out) -> (N, C, H, W)"""
    N, C, H, W = x_shape
    H_out = H + 2 * pad - kh + 1
    W_out = W + 2 * pad - kw + 1
    cols = cols.transpose(0, 2, 1).reshape(N, H_out, W_out, C, kh, kw)
    cols = cols.transpose(0, 3, 1, 2, 4, 5)  # (N, C, H_out, W_out, kh, kw)
    x_pad = np.zeros((N, C, H + 2 * pad, W + 2 * pad), dtype=cols.dtype)
    # accumulate
    for i in range(kh):
        for j in range(kw):
            x_pad[:, :, i:i + H_out, j:j + W_out] += cols[:, :, :, :, i, j]
    if pad > 0:
        return x_pad[:, :, pad:-pad, pad:-pad]
    return x_pad


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]  # 64
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Per-pixel normalization
    mean = X.mean(axis=0, dtype=np.float64)
    std = X.std(axis=0, dtype=np.float64)
    std[std == 0] = 1.0
    X_norm = ((X - mean) / std).astype(np.float32)  # (N, 64)
    X_img = X_norm.reshape(-1, 1, 8, 8)  # (N, 1, 8, 8)

    # Initialize weights
    # conv: (NUM_FILTERS, 1, 3, 3)
    fan_in = 1 * FILTER_SIZE * FILTER_SIZE
    conv_w = (rng.uniform(-1, 1, (NUM_FILTERS, 1, FILTER_SIZE, FILTER_SIZE)) *
              math.sqrt(6.0 / fan_in)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    # fc: (NUM_FILTERS, C)
    fan_in_fc = NUM_FILTERS
    fc_w = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / fan_in_fc)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_img.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_img[idx]          # (B, 1, 8, 8)
            yy = y[idx]             # (B,)

            # Forward
            # im2col
            col = im2col(x, FILTER_SIZE, FILTER_SIZE, PADDING)  # (B, 9, 64)
            # col shape: (B, C*kh*kw, H_out*W_out) = (B, 9, 64)
            # conv_w: (F, 1, 3, 3) -> (F, 9)
            conv_w_flat = conv_w.reshape(NUM_FILTERS, -1)  # (F, 9)
            # (B, 9, 64) @ (9, F) -> (B, F, 64) but we want (B, F, 64) then add bias
            # Actually: for each batch, col[b] is (9, 64). We want (F, 64) = conv_w_flat @ col[b]
            # So we can do: conv_out = np.einsum('bij,fj->bfi', col, conv_w_flat)  # (B, F, 64)
            conv_out = np.matmul(conv_w_flat, col)  # (F, 9) @ (B, 9, 64) -> (B, F, 64) via broadcasting? No.
            # Better: reshape col to (B, 9, 64), then use tensordot.
            # conv_out = np.tensordot(conv_w_flat, col, axes=([1], [1]))  # (F, B, 64) -> transpose to (B, F, 64)
            conv_out = np.tensordot(conv_w_flat, col, axes=([1], [1])).transpose(1, 0, 2)  # (B, F, 64)
            conv_out += conv_b.reshape(1, NUM_FILTERS, 1)
            # ReLU
            h = np.maximum(conv_out, 0.0)  # (B, F, 64)
            # Global average pooling over spatial dim (64)
            pooled = h.mean(axis=2)  # (B, F)
            # FC
            logits = pooled @ fc_w + fc_b  # (B, C)

            # Softmax + cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)  # (B, C)

            # Backward FC
            grad_fc_w = pooled.T @ grad_logits + L2 * fc_w  # (F, C)
            grad_fc_b = grad_logits.sum(axis=0)              # (C,)
            grad_pooled = grad_logits @ fc_w.T               # (B, F)

            # Backward pooling (average)
            grad_h = grad_pooled[:, :, None] / 64.0  # (B, F, 1) -> broadcast to (B, F, 64)

            # Backward ReLU
            grad_h[conv_out <= 0] = 0.0

            # Backward conv
            # grad_h: (B, F, 64)
            # col: (B, 9, 64)
            # grad_conv_w_flat = grad_h @ col.transpose(0, 2, 1) summed over batch? Actually:
            # For each filter f: grad_conv_w_flat[f] = sum_b grad_h[b, f, :] @ col[b].T  (64, 9)
            # So: grad_conv_w_flat = np.einsum('bfi,bji->fj', grad_h, col)  # (F, 9)
            grad_conv_w_flat = np.einsum('bfi,bji->fj', grad_h, col) + L2 * conv_w_flat
            grad_conv_b = grad_h.sum(axis=(0, 2))  # (F,)

            # Reshape grad_conv_w_flat to (F, 1, 3, 3)
            grad_conv_w = grad_conv_w_flat.reshape(NUM_FILTERS, 1, FILTER_SIZE, FILTER_SIZE)

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t = epoch * (n // BATCH) + (s // BATCH) + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Magic: 0x434E4E31 ('CNN1' little-endian)
    # int32: d, C, NUM_FILTERS, FILTER_SIZE
    # float32: mean[64], std[64]
    # float32: conv_w[NUM_FILTERS, 1, 3, 3] (144)
    # float32: conv_b[NUM_FILTERS] (16)
    # float32: fc_w[NUM_FILTERS, C] (160)
    # float32: fc_b[C] (10)
    magic = 0x434E4E31
    header = struct.pack("<5i", magic, d, C, NUM_FILTERS, FILTER_SIZE)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8). Output: one byte class index. */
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
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 10 || F != 16 || K != 3) { fprintf(stderr, "bad weights dims\n"); return 3; }
    // Expected size: header 5*4=20, mean[64], std[64], conv_w[16*1*3*3=144], conv_b[16], fc_w[16*10=160], fc_b[10]
    // total floats = 64+64+144+16+160+10 = 458 floats = 1832 bytes + 20 = 1852 bytes
    if (nw != 20 + 458 * 4) { fprintf(stderr, "bad weights size %ld != %d\n", nw, 20+458*4); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + 64;
    const float *conv_w = std + 64;
    const float *conv_b = conv_w + 144;
    const float *fc_w = conv_b + 16;
    const float *fc_b = fc_w + 160;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float in_norm[64];
    float conv_out[16][64];   // after conv + bias, before ReLU
    float pooled[16];
    float logits[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Normalize
        for (int j = 0; j < 64; j++) {
            in_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution: 16 filters, 3x3, padding=1, stride=1 -> 8x8 = 64 positions
        // Input is 8x8 (1 channel). We'll loop over filters, then output positions.
        for (int f = 0; f < 16; f++) {
            const float *w = conv_w + f * 9;  // 3x3 = 9 weights
            float bias = conv_b[f];
            for (int oy = 0; oy < 8; oy++) {
                for (int ox = 0; ox < 8; ox++) {
                    float sum = bias;
                    for (int ky = 0; ky < 3; ky++) {
                        int iy = oy + ky - 1;
                        for (int kx = 0; kx < 3; kx++) {
                            int ix = ox + kx - 1;
                            if (iy >= 0 && iy < 8 && ix >= 0 && ix < 8) {
                                float val = in_norm[iy * 8 + ix];
                                sum += val * w[ky * 3 + kx];
                            }
                        }
                    }
                    conv_out[f][oy * 8 + ox] = sum;
                }
            }
        }

        // ReLU + global average pooling
        for (int f = 0; f < 16; f++) {
            float sum = 0.0f;
            for (int p = 0; p < 64; p++) {
                float v = conv_out[f][p];
                if (v > 0.0f) sum += v;
            }
            pooled[f] = sum / 64.0f;
        }

        // Fully connected
        for (int c = 0; c < 10; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < 16; f++) {
                sum += pooled[f] * fc_w[f * 10 + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < 10; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```