```hypothesis
Family: label-cnn (tiny convolutional net). The 8×8 digit images have strong local spatial structure that fully-connected models ignore unless they learn it redundantly. A single 3×3 convolutional layer with 8 filters, global average pooling, and a 10-way linear head has only ~170 parameters, trains in seconds, and should reach ≥0.975 dev accuracy (beating label-linear's 0.9613) at ~6k Ir/item (between label-linear and label-mlp16). Failure: dev accuracy ≤0.965 or Ir/item >15k.
```

```python
"""label-cnn: tiny CNN for 8x8 digit images (1 conv 3x3, 8 filters, ReLU, GAP, linear).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
EPOCHS = 30           # ~20k samples/epoch, 30 epochs = 600k samples
N_FILTERS = 8
FILTER_SIZE = 3       # 3x3
PADDING = 1           # keep 8x8
CLASSES = 10
IN_H, IN_W = 8, 8
IN_CH = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kh, kw, pad, stride=1):
    """x: (N, C, H, W) -> (N*OH*OW, C*kh*kw)"""
    N, C, H, W = x.shape
    OH = (H + 2*pad - kh)//stride + 1
    OW = (W + 2*pad - kw)//stride + 1
    x_pad = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='constant')
    col = np.zeros((N, C, kh, kw, OH, OW), dtype=x.dtype)
    for y in range(kh):
        y_max = y + stride*OH
        for x_ in range(kw):
            x_max = x_ + stride*OW
            col[:, :, y, x_, :, :] = x_pad[:, :, y:y_max:stride, x_:x_max:stride]
    return col.transpose(0, 4, 5, 1, 2, 3).reshape(N*OH*OW, C*kh*kw), OH, OW

def col2im(col, N, C, H, W, kh, kw, pad, stride=1):
    OH = (H + 2*pad - kh)//stride + 1
    OW = (W + 2*pad - kw)//stride + 1
    col = col.reshape(N, OH, OW, C, kh, kw).transpose(0, 3, 4, 5, 1, 2)
    x_pad = np.zeros((N, C, H + 2*pad, W + 2*pad), dtype=col.dtype)
    for y in range(kh):
        y_max = y + stride*OH
        for x_ in range(kw):
            x_max = x_ + stride*OW
            x_pad[:, :, y:y_max:stride, x_:x_max:stride] += col[:, :, y, x_, :, :]
    return x_pad[:, :, pad:pad+H, pad:pad+W]

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 10
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]

    # Normalize pixels to [0,1] (original 0..16)
    X = (X.astype(np.float32) / 16.0).reshape(N, 1, IN_H, IN_W)

    rng = np.random.default_rng(SEED)
    # Conv weights: (out_ch, in_ch, kh, kw)
    W_conv = rng.normal(0, math.sqrt(2.0/(IN_CH*FILTER_SIZE*FILTER_SIZE)), (N_FILTERS, IN_CH, FILTER_SIZE, FILTER_SIZE)).astype(np.float32)
    b_conv = np.zeros(N_FILTERS, np.float32)
    # FC weights: (classes, n_filters)
    W_fc = rng.normal(0, math.sqrt(2.0/N_FILTERS), (CLASSES, N_FILTERS)).astype(np.float32)
    b_fc = np.zeros(CLASSES, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    OH = OW = IN_H  # with padding=1, stride=1

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]
            yy = y[idx]
            bs = len(idx)

            # Forward
            col, _, _ = im2col(x, FILTER_SIZE, FILTER_SIZE, PADDING)
            conv_out = col @ W_conv.reshape(N_FILTERS, -1).T + b_conv  # (bs*OH*OW, N_FILTERS)
            conv_out = np.maximum(conv_out, 0)  # ReLU
            conv_out = conv_out.reshape(bs, OH, OW, N_FILTERS).transpose(0, 3, 1, 2)  # (bs, N_FILTERS, OH, OW)
            gap = conv_out.mean(axis=(2,3))  # (bs, N_FILTERS)
            logits = gap @ W_fc.T + b_fc  # (bs, CLASSES)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yy] -= 1.0
            grad_logits = (probs / bs).astype(np.float32)

            # Backward FC
            grad_W_fc = grad_logits.T @ gap + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)
            grad_gap = grad_logits @ W_fc  # (bs, N_FILTERS)

            # Backward GAP
            grad_conv_out = np.zeros_like(conv_out)
            for c in range(N_FILTERS):
                grad_conv_out[:, c, :, :] = grad_gap[:, c:c+1] / (OH*OW)

            # Backward ReLU
            grad_conv_out[conv_out <= 0] = 0

            # Backward Conv (via im2col)
            grad_col = grad_conv_out.transpose(0, 2, 3, 1).reshape(bs*OH*OW, N_FILTERS)
            col, _, _ = im2col(x, FILTER_SIZE, FILTER_SIZE, PADDING)
            grad_W_conv = grad_col.T @ col  # (N_FILTERS, IN_CH*kh*kw)
            grad_W_conv = grad_W_conv.reshape(N_FILTERS, IN_CH, FILTER_SIZE, FILTER_SIZE) + L2 * W_conv
            grad_b_conv = grad_col.sum(axis=0)

            # Adam update
            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights: magic, n_filters, filter_size, padding, classes, in_ch, in_h, in_w
    # Then conv weights (N_FILTERS, IN_CH, FS, FS), conv bias (N_FILTERS), fc weights (CLASSES, N_FILTERS), fc bias (CLASSES)
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<8i", magic, N_FILTERS, FILTER_SIZE, PADDING, CLASSES, IN_CH, IN_H, IN_W)
    body = (W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() +
            b_fc.astype("<f4").tobytes())
    expected = 32 + (N_FILTERS*IN_CH*FILTER_SIZE*FILTER_SIZE + N_FILTERS + CLASSES*N_FILTERS + CLASSES)*4
    assert len(header) + len(body) == expected
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn infer: ./infer weights.bin in.rec N
 * Tiny CNN: 1 conv 3x3 (8 filters, pad=1), ReLU, global avg pool, linear 8->10.
 * Input record: 64 bytes (8x8 row-major, values 0..16). Output: 1 byte class 0..9. */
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
    if (nw < 32 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_filters = hd[1], fs = hd[2], pad = hd[3], classes = hd[4], in_ch = hd[5], in_h = hd[6], in_w = hd[7];
    if (!(n_filters == 8 && fs == 3 && pad == 1 && classes == 10 && in_ch == 1 && in_h == 8 && in_w == 8)) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    size_t expected = 32 + (size_t)(n_filters*in_ch*fs*fs + n_filters + classes*n_filters + classes)*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 8);
    const float *W_conv = p; p += n_filters * in_ch * fs * fs;
    const float *b_conv = p; p += n_filters;
    const float *W_fc = p; p += (size_t)classes * n_filters;
    const float *b_fc = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float conv_out[8][8][8];   // [filter][y][x]
    float gap[8];
    float logits[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Normalize to [0,1] and arrange as [1][8][8]
        float img[1][8][8];
        for (int y = 0; y < 8; y++) {
            for (int x_ = 0; x_ < 8; x_++) {
                img[0][y][x_] = xi[y*8 + x_] / 16.0f;
            }
        }

        // Convolution: 8 filters, 3x3, pad=1, stride=1 -> 8x8 per filter
        for (int f = 0; f < n_filters; f++) {
            const float *wf = W_conv + f * in_ch * fs * fs;
            float bf = b_conv[f];
            for (int y = 0; y < 8; y++) {
                for (int x_ = 0; x_ < 8; x_++) {
                    float sum = bf;
                    for (int dy = 0; dy < 3; dy++) {
                        int iy = y + dy - 1;
                        for (int dx = 0; dx < 3; dx++) {
                            int ix = x_ + dx - 1;
                            if (iy >= 0 && iy < 8 && ix >= 0 && ix < 8) {
                                sum += img[0][iy][ix] * wf[dy*3 + dx];
                            }
                        }
                    }
                    conv_out[f][y][x_] = sum > 0.0f ? sum : 0.0f;  // ReLU
                }
            }
        }

        // Global average pooling
        for (int f = 0; f < n_filters; f++) {
            float sum = 0.0f;
            for (int y = 0; y < 8; y++)
                for (int x_ = 0; x_ < 8; x_++)
                    sum += conv_out[f][y][x_];
            gap[f] = sum / 64.0f;
        }

        // Linear layer
        for (int c = 0; c < classes; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < n_filters; f++)
                sum += gap[f] * W_fc[c * n_filters + f];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < classes; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;

        put_rec(stdout, &best, 1);
    }
    return 0;
}
```