```hypothesis
Family: label-cnn (tiny convolutional network). The 8x8 digit images have strong local spatial structure (strokes, loops) that per-pixel linear models ignore. A single 3x3 convolution with 16 filters + 2x2 max pooling + linear classifier captures translation-invariant local patterns with ~2.7k parameters. It should exceed label-linear (0.961) and approach label-mlp16 (0.977) at moderate CPU cost. Failure: dev accuracy ≤ 0.965 or inference cost > 2× label-linear.
```
```python
"""label-cnn: tiny CNN for 8x8 ordinal pixel inputs (64 bytes, 0..16).
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: Input(1,8,8) -> Conv2d(16,3x3,pad=1) -> ReLU -> MaxPool2d(2x2) -> Linear(256,10).
Deterministic (seed=1), single thread, Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format (little-endian): magic=0x434E4E31, d=64, H=16, C=10;
float32 conv_w[16,1,3,3], conv_b[16], fc_w[10,256], fc_b[10]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
C_OUT, KH, KW = 16, 3, 3
POOL = 2
FC_IN = (8 // POOL) * (8 // POOL) * C_OUT  # 4*4*16 = 256


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, kh, kw, pad):
    """x: (n, 1, 8, 8) -> (n, 8*8, kh*kw) with padding=1"""
    n = x.shape[0]
    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode='constant')
    cols = np.zeros((n, 8 * 8, kh * kw), dtype=np.float32)
    for i in range(8):
        for j in range(8):
            patch = x_pad[:, :, i:i + kh, j:j + kw].reshape(n, -1)
            cols[:, i * 8 + j, :] = patch
    return cols


def max_pool2d(x, pool):
    """x: (n, c, h, w) with h,w divisible by pool -> (n, c, h/pool, w/pool)"""
    n, c, h, w = x.shape
    out_h, out_w = h // pool, w // pool
    x = x.reshape(n, c, out_h, pool, out_w, pool)
    return x.max(axis=(3, 5))


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert X_bytes.shape[1] == 64 and C == 10

    # Normalize pixels to [0,1] (ordinal 0..16)
    X = (X_bytes.astype(np.float32) / 16.0).reshape(-1, 1, 8, 8)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # He init for conv
    fan_in = KH * KW
    conv_w = (rng.normal(0, math.sqrt(2.0 / fan_in), (C_OUT, 1, KH, KW))).astype(np.float32)
    conv_b = np.zeros(C_OUT, np.float32)
    # Xavier for fc
    fc_w = (rng.uniform(-1, 1, (C, FC_IN)) * math.sqrt(6.0 / (FC_IN + C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x, yy = X[idx], y[idx]
            bsz = x.shape[0]

            # Forward
            col = im2col(x, KH, KW, 1)                 # (bsz, 64, 9)
            conv_out = col @ conv_w.reshape(C_OUT, -1).T + conv_b  # (bsz, 64, 16)
            conv_out = conv_out.transpose(0, 2, 1).reshape(bsz, C_OUT, 8, 8)
            relu_out = np.maximum(conv_out, 0)
            pool_out = max_pool2d(relu_out, POOL)      # (bsz, 16, 4, 4)
            flat = pool_out.reshape(bsz, FC_IN)
            logits = flat @ fc_w.T + fc_b              # (bsz, 10)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            probs /= bsz

            # Backprop
            grad_fc_w = probs.T @ flat + L2 * fc_w
            grad_fc_b = probs.sum(axis=0)
            grad_flat = probs @ fc_w                    # (bsz, 256)
            grad_pool = grad_flat.reshape(bsz, C_OUT, 4, 4)

            # MaxPool backward: route gradient to max positions
            grad_relu = np.zeros_like(relu_out)
            for i in range(4):
                for j in range(4):
                    h_s, h_e = i * POOL, (i + 1) * POOL
                    w_s, w_e = j * POOL, (j + 1) * POOL
                    window = relu_out[:, :, h_s:h_e, w_s:w_e]
                    max_vals = window.max(axis=(2, 3), keepdims=True)
                    mask = (window == max_vals)
                    grad_relu[:, :, h_s:h_e, w_s:w_e] += mask * grad_pool[:, :, i:i+1, j:j+1]

            # ReLU backward
            grad_conv = grad_relu * (conv_out > 0)

            # Conv backward via im2col
            grad_conv_col = grad_conv.transpose(0, 2, 3, 1).reshape(bsz, 64, C_OUT)  # (bsz, 64, 16)
            col = im2col(x, KH, KW, 1)  # (bsz, 64, 9)
            grad_conv_w = np.zeros_like(conv_w)
            for c_out in range(C_OUT):
                grad_conv_w[c_out, 0] = (grad_conv_col[:, :, c_out].T @ col).reshape(KH, KW)
            grad_conv_b = grad_conv_col.sum(axis=(0, 1))

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, H, C; then conv_w, conv_b, fc_w, fc_b all float32 little-endian
    out = struct.pack("<4i", 0x434E4E31, 64, C_OUT, C)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 pixels 0..16). Output: 1 byte class 0..9.
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d=64, H=16, C=10
 *   float32 conv_w[16][1][3][3] (144), conv_b[16] (16)
 *   float32 fc_w[10][256] (2560), fc_b[10] (10)
 * Total 16 + 4*(144+16+2560+10) = 10936 bytes. */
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

#define CONV_OUT_CH 16
#define CONV_K 3
#define POOL 2
#define FC_IN (4*4*CONV_OUT_CH)  // 256

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw != 10936 || hd[0] != 0x434E4E31 || hd[1] != 64 || hd[2] != CONV_OUT_CH || hd[3] != 10) {
        fprintf(stderr, "bad weights (size=%ld, magic=0x%x, d=%d, H=%d, C=%d)\n", nw, hd[0], hd[1], hd[2], hd[3]);
        return 3;
    }
    const float *p = (const float *)(hd + 4);
    const float *conv_w = p; p += CONV_OUT_CH * 1 * CONV_K * CONV_K;  // 144
    const float *conv_b = p; p += CONV_OUT_CH;                        // 16
    const float *fc_w = p; p += 10 * FC_IN;                           // 2560
    const float *fc_b = p;                                            // 10

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float conv_out[CONV_OUT_CH][8][8];
    float relu_out[CONV_OUT_CH][8][8];
    float pool_out[CONV_OUT_CH][4][4];
    float flat[FC_IN];
    float logits[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Normalize input to [0,1] in float
        float in[8][8];
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                in[r][c] = xi[r * 8 + c] / 16.0f;

        // Conv2d: 16 filters, 3x3, pad=1, stride=1
        for (int oc = 0; oc < CONV_OUT_CH; oc++) {
            for (int r = 0; r < 8; r++) {
                for (int c = 0; c < 8; c++) {
                    float sum = conv_b[oc];
                    for (int kr = 0; kr < CONV_K; kr++) {
                        int ir = r + kr - 1;
                        for (int kc = 0; kc < CONV_K; kc++) {
                            int ic = c + kc - 1;
                            if (ir >= 0 && ir < 8 && ic >= 0 && ic < 8) {
                                float w = conv_w[((oc * 1 + 0) * CONV_K + kr) * CONV_K + kc];
                                sum += in[ir][ic] * w;
                            }
                        }
                    }
                    conv_out[oc][r][c] = sum;
                }
            }
        }

        // ReLU
        for (int oc = 0; oc < CONV_OUT_CH; oc++)
            for (int r = 0; r < 8; r++)
                for (int c = 0; c < 8; c++)
                    relu_out[oc][r][c] = fmaxf(conv_out[oc][r][c], 0.0f);

        // MaxPool 2x2
        for (int oc = 0; oc < CONV_OUT_CH; oc++)
            for (int r = 0; r < 4; r++)
                for (int c = 0; c < 4; c++) {
                    float m = relu_out[oc][r*2][c*2];
                    m = fmaxf(m, relu_out[oc][r*2][c*2+1]);
                    m = fmaxf(m, relu_out[oc][r*2+1][c*2]);
                    m = fmaxf(m, relu_out[oc][r*2+1][c*2+1]);
                    pool_out[oc][r][c] = m;
                }

        // Flatten
        int idx = 0;
        for (int oc = 0; oc < CONV_OUT_CH; oc++)
            for (int r = 0; r < 4; r++)
                for (int c = 0; c < 4; c++)
                    flat[idx++] = pool_out[oc][r][c];

        // FC + bias
        for (int cl = 0; cl < 10; cl++) {
            float sum = fc_b[cl];
            for (int j = 0; j < FC_IN; j++)
                sum += flat[j] * fc_w[cl * FC_IN + j];
            logits[cl] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int cl = 1; cl < 10; cl++)
            if (logits[cl] > logits[best]) best = (unsigned char)cl;

        put_rec(stdout, &best, 1);
    }
    return 0;
}
```