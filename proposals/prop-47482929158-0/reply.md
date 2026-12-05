```hypothesis
The label-cnn family uses a tiny convolutional network: one 3×3 convolutional layer with 16 filters (padding=1), ReLU, global average pooling, and a linear classifier. This exploits the 2D spatial structure of the 8×8 optdigits images, which a linear model ignores. The model is small (≈1.8 KiB weights) and inference is fast (≈16×3×3×8×8 + 16×10 multiply-adds per item). If dev accuracy does not exceed 0.965, the spatial inductive bias does not help enough.
```

```python
"""label-cnn: tiny CNN for 8x8 ordinal images.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
H = 16          # number of convolutional filters
KERNEL = 3
PAD = 1
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MAGIC = 0x434E4E31  # 'CNN1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sliding_window(x, kernel, pad):
    """x: (B, H, W) -> patches (B, H, W, kernel, kernel) with zero padding."""
    B, H, W = x.shape
    x_pad = np.pad(x, ((0,0),(pad,pad),(pad,pad)), mode='constant')
    from numpy.lib.stride_tricks import sliding_window_view
    return sliding_window_view(x_pad, (kernel, kernel), axis=(1,2))

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]  # 64
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Normalize per pixel
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_norm = ((X - mu) / sd).astype(np.float32)  # (n, 64)
    X_img = X_norm.reshape(-1, 8, 8)  # (n, 8, 8)

    n = X_img.shape[0]

    # Initialize weights
    # conv: (H, 3, 3)
    fan_in = KERNEL * KERNEL
    conv_w = (rng.uniform(-1, 1, (H, KERNEL, KERNEL)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    # fc: (C, H)
    fc_w = (rng.uniform(-1, 1, (C, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_img[idx]          # (b, 8, 8)
            yy = y[idx]             # (b,)
            b = x.shape[0]

            # Forward
            patches = sliding_window(x, KERNEL, PAD)  # (b, 8, 8, 3, 3)
            # conv: (b, 8, 8, H)
            conv_out = np.einsum('bijkl,hkl->bijh', patches, conv_w) + conv_b
            h = np.maximum(conv_out, 0)  # ReLU
            # global average pooling: (b, H)
            pooled = h.mean(axis=(1,2))
            # linear: (b, C)
            logits = pooled @ fc_w.T + fc_b

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            probs /= b

            # Backward
            # fc gradients
            grad_fc_w = probs.T @ pooled + L2 * fc_w
            grad_fc_b = probs.sum(axis=0)

            # pooled gradients
            grad_pooled = probs @ fc_w  # (b, H)

            # pooling gradients: divide by 8*8=64
            grad_h = grad_pooled[:, None, None, :] / 64.0  # (b, 1, 1, H)
            # ReLU gradient
            grad_conv_out = grad_h * (conv_out > 0)

            # conv gradients
            # conv_w: (H, 3, 3)
            grad_conv_w = np.einsum('bijh,bijkl->hkl', grad_conv_out, patches) + L2 * conv_w
            grad_conv_b = grad_conv_out.sum(axis=(0,1,2))

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # order: mean[64], std[64], conv_w[H*3*3], conv_b[H], fc_w[C*H], fc_b[C]
    flat = np.concatenate([
        mu, sd,
        conv_w.ravel(), conv_b,
        fc_w.ravel(), fc_b
    ]).astype('<f4')
    header = struct.pack('<4i', MAGIC, d, H, C)
    open(sys.argv[4], 'wb').write(header + flat.tobytes())

if __name__ == '__main__':
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 ordinal). Output: one byte class index. */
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
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || H != 16 || C != 10) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16 + 4L * (64 + 64 + H*3*3 + H + C*H + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *mean = p; p += 64;
    const float *std  = p; p += 64;
    const float *conv_w = p; p += H*3*3;
    const float *conv_b = p; p += H;
    const float *fc_w = p; p += C*H;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float img[8][8];
    float conv_out[8][8][16];
    float pooled[16];
    float scores[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Normalize and reshape
        for (int idx = 0; idx < 64; idx++) {
            int r = idx / 8, c = idx % 8;
            img[r][c] = (xi[idx] - mean[idx]) / std[idx];
        }

        // Convolution with padding=1
        for (int f = 0; f < H; f++) {
            const float *kw = conv_w + f*9;
            for (int r = 0; r < 8; r++) {
                for (int c = 0; c < 8; c++) {
                    float sum = conv_b[f];
                    for (int dr = 0; dr < 3; dr++) {
                        int rr = r + dr - 1;
                        for (int dc = 0; dc < 3; dc++) {
                            int cc = c + dc - 1;
                            float val = (rr >= 0 && rr < 8 && cc >= 0 && cc < 8) ? img[rr][cc] : 0.0f;
                            sum += val * kw[dr*3 + dc];
                        }
                    }
                    conv_out[r][c][f] = sum > 0 ? sum : 0.0f; // ReLU
                }
            }
        }

        // Global average pooling
        for (int f = 0; f < H; f++) {
            float sum = 0.0f;
            for (int r = 0; r < 8; r++)
                for (int c = 0; c < 8; c++)
                    sum += conv_out[r][c][f];
            pooled[f] = sum / 64.0f;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < H; f++)
                sum += pooled[f] * fc_w[c*H + f];
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```