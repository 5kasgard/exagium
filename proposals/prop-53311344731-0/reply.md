```hypothesis
Family: label-cnn (tiny 1-conv-layer CNN). The 8x8 digit images suit convolutional weight sharing; a 3x3 kernel with 8 filters, global average pooling, and a linear head gives strong accuracy with few parameters (~170). Expect >0.985 dev accuracy at <10k Ir/item. Failure: if accuracy ≤0.979 or Ir/item >20k.
```

```python
"""label-cnn: tiny CNN for 8x8 optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: 8x8 input -> 3x3 conv (8 filters, pad=1) -> ReLU -> global avg pool -> linear (10 classes).
Exported weights: magic 0x434E4E31, d, H, C; float32 mean[d], inv_std[d], conv_w[H][9], conv_b[H], linear_w[H][C], linear_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
EPOCHS = 50
BATCH = 64
H = 8  # number of filters
KERNEL = 3
PAD = 1
IN_H, IN_W = 8, 8
OUT_H, OUT_W = IN_H, IN_W  # with padding=1
C = 10

rng = np.random.default_rng(SEED)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col_indices(h, w, kh, kw, pad):
    """Return indices to extract patches from (h,w) image."""
    oh = h + 2 * pad - kh + 1
    ow = w + 2 * pad - kw + 1
    i0 = np.repeat(np.arange(kh), kw)
    i0 = np.tile(i0, oh * ow)
    j0 = np.tile(np.arange(kw), kh)
    j0 = np.tile(j0, oh * ow)
    i1 = np.repeat(np.arange(oh), ow * kh * kw)
    j1 = np.tile(np.repeat(np.arange(ow), kh * kw), oh)
    i = i0 + i1 - pad
    j = j0 + j1 - pad
    # mask for valid positions (should be all valid with pad=1)
    mask = (i >= 0) & (i < h) & (j >= 0) & (j < w)
    i = i[mask]
    j = j[mask]
    return i, j, oh, ow


# Precompute im2col indices for 8x8, 3x3, pad=1
IDX_I, IDX_J, OH, OW = im2col_indices(IN_H, IN_W, KERNEL, KERNEL, PAD)
PATCH_SIZE = KERNEL * KERNEL  # 9
NUM_PATCHES = OH * OW  # 64


def im2col(X):
    """X: (N, 1, H, W) -> (N, PATCH_SIZE, NUM_PATCHES)"""
    N = X.shape[0]
    # X shape (N, 1, 8, 8)
    cols = X[:, 0, IDX_I, IDX_J]  # (N, PATCH_SIZE * NUM_PATCHES)
    return cols.reshape(N, PATCH_SIZE, NUM_PATCHES)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    C = card["classes"]
    assert C == 10

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]

    # Normalization stats on full training set (final training)
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    inv_std = 1.0 / std

    X_norm = (X_bytes.astype(np.float32) - mean) * inv_std  # (N, 64)
    X_4d = X_norm.reshape(N, 1, IN_H, IN_W)  # (N, 1, 8, 8)

    # Initialize weights
    # conv_w: (H, PATCH_SIZE)
    conv_w = (rng.normal(0, math.sqrt(2.0 / PATCH_SIZE), (H, PATCH_SIZE))).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    # linear_w: (H, C)
    linear_w = (rng.normal(0, math.sqrt(2.0 / (H + C)), (H, C))).astype(np.float32)
    linear_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, linear_w, linear_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x = X_4d[idx]  # (B, 1, 8, 8)
            yy = y[idx]
            B = x.shape[0]

            # Forward
            cols = im2col(x)  # (B, 9, 64)
            # conv: (B, 9, 64) @ (9, H) -> (B, H, 64)
            conv_out = np.matmul(cols.transpose(0, 2, 1), conv_w.T) + conv_b  # (B, 64, H)
            conv_out = conv_out.transpose(0, 2, 1)  # (B, H, 64)
            relu_out = np.maximum(conv_out, 0)
            # global average pool over 64 spatial positions
            pooled = relu_out.mean(axis=2)  # (B, H)
            logits = pooled @ linear_w + linear_b  # (B, C)

            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, C)

            # Backward linear
            grad_linear_w = pooled.T @ grad_logits  # (H, C)
            grad_linear_b = grad_logits.sum(axis=0)  # (C,)
            grad_pooled = grad_logits @ linear_w.T  # (B, H)

            # Backward pool (average)
            grad_relu = grad_pooled[:, :, None] / NUM_PATCHES  # (B, H, 1) -> broadcast to (B, H, 64)
            # Backward ReLU
            grad_conv = grad_relu * (conv_out > 0)  # (B, H, 64)
            # Backward conv
            grad_conv_t = grad_conv.transpose(0, 2, 1)  # (B, 64, H)
            grad_conv_w = np.matmul(cols.transpose(0, 2, 1), grad_conv_t).sum(axis=0).T  # (H, 9)
            grad_conv_b = grad_conv_t.sum(axis=(0, 1))  # (H,)

            grads = [grad_conv_w, grad_conv_b, grad_linear_w, grad_linear_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    magic = 0x434E4E31  # "CNN1"
    header = struct.pack("<4i", magic, d, H, C)
    # mean[d], inv_std[d]
    body = mean.astype("<f4").tobytes() + inv_std.astype("<f4").tobytes()
    # conv_w[H][9], conv_b[H]
    body += conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    # linear_w[H][C], linear_b[C]
    body += linear_w.astype("<f4").tobytes() + linear_b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input: 64-byte records (8x8 pixels 0..16). Output: one byte class 0..9.
 * Weights format: magic 0x434E4E31, int32 d, H, C; float32 mean[d], inv_std[d],
 *   conv_w[H][9], conv_b[H], linear_w[H][C], linear_b[C]. */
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
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || H != 8 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *mean = ptr; ptr += d;
    const float *inv_std = ptr; ptr += d;
    const float *conv_w = ptr; ptr += H * 9;
    const float *conv_b = ptr; ptr += H;
    const float *linear_w = ptr; ptr += H * C;
    const float *linear_b = ptr; ptr += C;

    long expected = 16 + 4L * (2L * d + 9L * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float norm_in[64];
    float conv_out[8][64];
    float pooled[8];
    float logits[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Normalize
        for (int j = 0; j < 64; j++) {
            norm_in[j] = (xi[j] - mean[j]) * inv_std[j];
        }

        // Convolution: 8 filters, 3x3, pad=1 on 8x8 -> 8x8 output (64 positions)
        // Precomputed patch indices (same as training)
        // We'll hardcode the 3x3 kernel offsets for 8x8 with pad=1.
        // For each output position (oy, ox) in 0..7, the input patch covers oy-1..oy+1, ox-1..ox+1.
        for (int f = 0; f < H; f++) {
            const float *w = conv_w + f * 9;
            float b = conv_b[f];
            for (int oy = 0; oy < 8; oy++) {
                for (int ox = 0; ox < 8; ox++) {
                    float sum = b;
                    for (int ky = -1; ky <= 1; ky++) {
                        int iy = oy + ky;
                        for (int kx = -1; kx <= 1; kx++) {
                            int ix = ox + kx;
                            float val = 0.0f;
                            if (iy >= 0 && iy < 8 && ix >= 0 && ix < 8) {
                                val = norm_in[iy * 8 + ix];
                            }
                            int w_idx = (ky + 1) * 3 + (kx + 1);
                            sum += val * w[w_idx];
                        }
                    }
                    conv_out[f][oy * 8 + ox] = sum > 0.0f ? sum : 0.0f; // ReLU
                }
            }
        }

        // Global average pooling
        for (int f = 0; f < H; f++) {
            float sum = 0.0f;
            for (int p = 0; p < 64; p++) sum += conv_out[f][p];
            pooled[f] = sum / 64.0f;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = linear_b[c];
            for (int f = 0; f < H; f++) {
                sum += pooled[f] * linear_w[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```