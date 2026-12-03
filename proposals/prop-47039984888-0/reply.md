```hypothesis
Family: label-cnn (tiny 1-conv-layer CNN for 8x8 digits).
Why: The 8x8 spatial structure is ignored by linear/MLP models; a 3x3 convolution with 8 filters captures local strokes, then max-pool and a linear head. Only ~1.4k parameters, so training is fast and inference is a few hundred FLOPs/item.
Failure signal: If dev accuracy ≤ label-linear (0.9613) or inference cost exceeds label-mlp16 (~8k Ir/item), the spatial inductive bias isn't paying off.
```

```python
"""label-cnn: tiny CNN for 8x8 optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, numpy only.
Architecture: 8x8x1 -> conv3x3 (8 filters, pad=1) -> ReLU -> 2x2 maxpool -> flatten (128) -> linear (10).
Exported weights: magic 0x434E4E31, d=64, F=8, H=128, C=10;
float32 mean[64], std[64]; conv_W[8,1,3,3], conv_b[8]; fc_W[128,10], fc_b[10]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 50
F, KH, KW = 8, 3, 3          # 8 filters, 3x3 kernel
POOL = 2                      # 2x2 maxpool
H = (8 // POOL) * (8 // POOL) * F  # 4*4*8 = 128
C = 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, kh, kw, pad, stride):
    """x: (N, C, H, W) -> (N, OH, OW, C*kh*kw)"""
    N, C, H, W = x.shape
    OH = (H + 2 * pad - kh) // stride + 1
    OW = (W + 2 * pad - kw) // stride + 1
    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode='constant')
    col = np.lib.stride_tricks.as_strided(
        x_pad,
        shape=(N, OH, OW, C, kh, kw),
        strides=(x_pad.strides[0], x_pad.strides[2] * stride, x_pad.strides[3] * stride,
                 x_pad.strides[1], x_pad.strides[2], x_pad.strides[3]),
        writeable=False
    )
    return col.reshape(N, OH, OW, C * kh * kw)


def maxpool_forward(x, pool):
    N, C, H, W = x.shape
    OH, OW = H // pool, W // pool
    x_reshaped = x.reshape(N, C, OH, pool, OW, pool)
    return x_reshaped.max(axis=(3, 5))


def maxpool_backward(grad_out, x, pool):
    N, C, H, W = x.shape
    OH, OW = H // pool, W // pool
    grad_in = np.zeros_like(x)
    x_reshaped = x.reshape(N, C, OH, pool, OW, pool)
    max_mask = (x_reshaped == x_reshaped.max(axis=(3, 5), keepdims=True))
    grad_out_expanded = grad_out.reshape(N, C, OH, 1, OW, 1)
    grad_in_reshaped = grad_in.reshape(N, C, OH, pool, OW, pool)
    np.add.at(grad_in_reshaped, (slice(None), slice(None), slice(None), slice(None), slice(None), slice(None)),
              grad_out_expanded * max_mask / max_mask.sum(axis=(3, 5), keepdims=True))
    return grad_in


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N, d = X_bytes.shape
    assert d == 64 and card["classes"] == 10

    # per-pixel normalization
    mu = X_bytes.mean(axis=0).astype(np.float32)
    sd = X_bytes.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X = ((X_bytes - mu) / sd).astype(np.float32).reshape(N, 1, 8, 8)

    rng = np.random.default_rng(SEED)
    # He init for conv
    fan_in = KH * KW
    conv_W = rng.normal(0, math.sqrt(2.0 / fan_in), (F, 1, KH, KW)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # Xavier for fc
    fc_W = rng.normal(0, math.sqrt(2.0 / (H + C)), (H, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, fc_W, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x, yy = X[idx], y[idx]
            bsz = len(yy)

            # forward
            col = im2col(x, KH, KW, pad=1, stride=1)          # (bsz, 8, 8, 9)
            conv_out = col @ conv_W.reshape(F, -1).T + conv_b  # (bsz, 8, 8, F)
            conv_out = conv_out.transpose(0, 3, 1, 2)          # (bsz, F, 8, 8)
            relu_out = np.maximum(conv_out, 0)
            pool_out = maxpool_forward(relu_out, POOL)         # (bsz, F, 4, 4)
            flat = pool_out.reshape(bsz, H)
            logits = flat @ fc_W + fc_b

            # softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            grad_logits = probs / bsz

            # backward
            grad_fc_W = flat.T @ grad_logits + L2 * fc_W
            grad_fc_b = grad_logits.sum(axis=0)
            grad_flat = grad_logits @ fc_W.T
            grad_pool = grad_flat.reshape(bsz, F, 4, 4)
            grad_relu = maxpool_backward(grad_pool, relu_out, POOL)
            grad_conv = grad_relu.transpose(0, 2, 3, 1).reshape(bsz, 8, 8, F)
            grad_col = grad_conv @ conv_W.reshape(F, -1)       # (bsz, 8, 8, 9)
            grad_conv_W = grad_col.transpose(0, 3, 1, 2).reshape(bsz * 8 * 8, -1).T @ col.reshape(bsz * 8 * 8, -1)
            grad_conv_W = grad_conv_W.reshape(F, 1, KH, KW) + L2 * conv_W
            grad_conv_b = grad_conv.sum(axis=(0, 1, 2))

            grads = [grad_conv_W, grad_conv_b, grad_fc_W, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += conv_W.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    out += fc_W.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 pixels 0..16). Output record: 1 byte class 0..9.
 * Weights format: magic 0x434E4E31, int32 d=64, F=8, H=128, C=10;
 * float32 mean[64], std[64]; conv_W[8,1,3,3], conv_b[8]; fc_W[128,10], fc_b[10]. */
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
    int d = hd[1], F = hd[2], H = hd[3], C = hd[4];
    if (d != 64 || F != 8 || H != 128 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (64 * 2 + 8 * 9 + 8 + 128 * 10 + 10);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + 64;
    const float *conv_W = std + 64;
    const float *conv_b = conv_W + 8 * 9;
    const float *fc_W = conv_b + 8;
    const float *fc_b = fc_W + 128 * 10;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(8 * 8 * 8 * sizeof(float));   // F=8, 8x8
    float *pool_out = malloc(8 * 4 * 4 * sizeof(float));   // F=8, 4x4
    float *flat = malloc(128 * sizeof(float));
    float *logits = malloc(10 * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize and reshape to 1x8x8
        float in[64];
        for (int p = 0; p < 64; p++) in[p] = (xi[p] - mean[p]) / std[p];

        // conv 3x3 pad=1 stride=1 -> 8x8x8
        for (int f = 0; f < 8; f++) {
            for (int y = 0; y < 8; y++) {
                for (int x_ = 0; x_ < 8; x_++) {
                    float sum = conv_b[f];
                    for (int dy = -1; dy <= 1; dy++) {
                        int yy = y + dy;
                        if (yy < 0 || yy >= 8) continue;
                        for (int dx = -1; dx <= 1; dx++) {
                            int xx = x_ + dx;
                            if (xx < 0 || xx >= 8) continue;
                            float v = in[yy * 8 + xx];
                            sum += v * conv_W[(f * 9) + (dy + 1) * 3 + (dx + 1)];
                        }
                    }
                    conv_out[(f * 64) + y * 8 + x_] = sum > 0 ? sum : 0; // ReLU fused
                }
            }
        }

        // maxpool 2x2 -> 8x4x4
        for (int f = 0; f < 8; f++) {
            for (int py = 0; py < 4; py++) {
                for (int px = 0; px < 4; px++) {
                    float m = conv_out[f * 64 + (py * 2) * 8 + (px * 2)];
                    float v = conv_out[f * 64 + (py * 2) * 8 + (px * 2 + 1)];
                    if (v > m) m = v;
                    v = conv_out[f * 64 + (py * 2 + 1) * 8 + (px * 2)];
                    if (v > m) m = v;
                    v = conv_out[f * 64 + (py * 2 + 1) * 8 + (px * 2 + 1)];
                    if (v > m) m = v;
                    pool_out[f * 16 + py * 4 + px] = m;
                }
            }
        }

        // flatten
        for (int f = 0; f < 8; f++)
            memcpy(flat + f * 16, pool_out + f * 16, 16 * sizeof(float));

        // fc
        for (int c = 0; c < 10; c++) {
            float sum = fc_b[c];
            for (int h = 0; h < 128; h++)
                sum += flat[h] * fc_W[h * 10 + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < 10; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```