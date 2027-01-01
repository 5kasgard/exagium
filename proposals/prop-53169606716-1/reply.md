```hypothesis
label-tinycnn: a tiny CNN with one 3x3 conv layer (8 filters), ReLU, global average pooling, and a linear classifier. On 8x8 optdigits, local translation invariance and weight sharing should capture stroke patterns better than linear or MLP, while the small model keeps inference fast (~5k ops). If dev accuracy is below 0.979 (label-gbdt) or instructions per item exceed 20k, the hypothesis fails.
```
```python
"""label-tinycnn: tiny CNN for 8x8 optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: input 64 bytes (0..16) -> /16.0 -> (1,8,8)
  Conv2d: 8 filters, 3x3, padding=1, stride=1 -> (8,8,8)
  ReLU
  GlobalAvgPool -> (8)
  Linear -> 10 classes
Trained with Adam (lr=3e-3, L2=1e-4), minibatch 64, epochs=min(100, ceil(600000/n)).
Weights exported as float32 little-endian: magic=0x54494E59, d=64, H=8, C=10, k=3,
then conv_w[H,1,3,3], conv_b[H], fc_w[H,C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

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
    cols = np.zeros((N, H, W, C, kh, kw), dtype=x.dtype)
    for i in range(kh):
        for j in range(kw):
            cols[:, :, :, :, i, j] = x_pad[:, :, i:i+H, j:j+W]
    return cols.reshape(N * H * W, C * kh * kw)

def col2im(cols, x_shape, kh, kw, pad):
    """Inverse of im2col for gradient wrt input (not needed here)."""
    pass  # not used

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    C = card["classes"]         # 10
    H = 8                       # number of filters
    kh = kw = 3                 # filter size
    pad = 1

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]

    # Normalize to [0,1] by dividing by 16 (max pixel value)
    X = (X_bytes.astype(np.float32) / 16.0).reshape(N, 1, 8, 8)

    rng = np.random.default_rng(SEED)

    # He init for conv (fan_in = 1*3*3 = 9)
    conv_w = (rng.normal(0, math.sqrt(2.0 / 9), (H, 1, kh, kw))).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    # Xavier init for fc (fan_in = H, fan_out = C)
    fc_w = (rng.normal(0, math.sqrt(2.0 / (H + C)), (H, C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    for epoch in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (B,1,8,8)
            yy = y[idx]         # (B,)
            B = x.shape[0]

            # Forward
            # im2col: (B*64, 9)
            cols = im2col(x, kh, kw, pad)          # (B*64, 9)
            conv_out = cols @ conv_w.reshape(H, -1).T + conv_b  # (B*64, H)
            conv_out = conv_out.reshape(B, 8, 8, H)             # (B,8,8,H)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=(1,2))                # (B, H)
            scores = pool_out @ fc_w + fc_b                     # (B, C)

            # Softmax cross-entropy loss and gradient
            max_s = scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dscores = probs / B                                 # (B, C)

            # Backward fc
            dfc_w = pool_out.T @ dscores + L2 * fc_w            # (H, C)
            dfc_b = dscores.sum(axis=0)                         # (C,)
            dpool = dscores @ fc_w.T                            # (B, H)

            # Backward pool -> relu
            drelu = np.repeat(np.repeat(dpool[:, None, None, :] / 64.0, 8, axis=1), 8, axis=2)  # (B,8,8,H)
            # Backward relu
            dconv = drelu * (conv_out > 0)                      # (B,8,8,H)
            dconv_flat = dconv.reshape(B * 64, H)               # (B*64, H)

            # Backward conv
            dconv_w = dconv_flat.T @ cols + L2 * conv_w.reshape(H, -1)  # (H, 9)
            dconv_b = dconv_flat.sum(axis=0)                          # (H,)

            grads = [dconv_w.reshape(H, 1, kh, kw), dconv_b, dfc_w, dfc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    magic = 0x54494E59  # 'TINY'
    header = struct.pack("<5I", magic, d, H, C, kh)
    # Order: conv_w[H,1,3,3], conv_b[H], fc_w[H,C], fc_b[C]
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (pixel counts 0..16). Output: one byte class 0..9.
 * Weights format: magic=0x54494E59, d=64, H=8, C=10, k=3,
 *   conv_w[H][1][3][3], conv_b[H], fc_w[H][C], fc_b[C] (all float32 LE). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x54494E59) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], k = hd[4];
    if (d != 64 || H != 8 || C != 10 || k != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected_floats = (long)H * 1 * k * k + H + (long)H * C + C;
    if (nw != 20 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += H * 9;
    const float *conv_b = p; p += H;
    const float *fc_w   = p; p += (long)H * C;
    const float *fc_b   = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float conv_out[8][8][8];   // [H][8][8] but we use [8][8][H] for locality
    float pool_out[8];
    float scores[10];

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if (rec_len != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        // Normalize input to [0,1] (divide by 16)
        float in[8][8];
        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 8; c++) {
                in[r][c] = xi[r * 8 + c] / 16.0f;
            }
        }

        // Conv + ReLU
        for (int h = 0; h < H; h++) {
            for (int r = 0; r < 8; r++) {
                for (int c = 0; c < 8; c++) {
                    float sum = conv_b[h];
                    for (int kr = 0; kr < 3; kr++) {
                        int rr = r + kr - 1;
                        for (int kc = 0; kc < 3; kc++) {
                            int cc = c + kc - 1;
                            if (rr >= 0 && rr < 8 && cc >= 0 && cc < 8) {
                                float w = conv_w[(h * 9) + kr * 3 + kc];
                                sum += in[rr][cc] * w;
                            }
                        }
                    }
                    conv_out[r][c][h] = sum > 0.0f ? sum : 0.0f;
                }
            }
        }

        // Global average pooling
        for (int h = 0; h < H; h++) {
            float sum = 0.0f;
            for (int r = 0; r < 8; r++)
                for (int c = 0; c < 8; c++)
                    sum += conv_out[r][c][h];
            pool_out[h] = sum / 64.0f;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int h = 0; h < H; h++)
                sum += pool_out[h] * fc_w[h * C + c];
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (scores[c] > scores[best]) best = (unsigned char)c;

        put_rec(stdout, &best, 1);
    }
    return 0;
}
```