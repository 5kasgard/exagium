```hypothesis
Family: label-cnn (small 2D CNN with one 3x3 convolutional layer, ReLU, global average pooling, and linear classifier).
Why: The 8x8 digit images have spatial structure; a 3x3 convolution with weight sharing captures local patterns more efficiently than a fully connected layer, potentially achieving higher accuracy than label-linear (0.9613) with still low inference cost (~5000 ops/item). The model is tiny (170 params) and deterministic.
Failure: If dev accuracy <= 0.9613 or inference cost exceeds label-mlp16 (8685 Ir/item), the family does not improve on the linear baseline.
```

```python
"""label-cnn: small 2D CNN for 8x8 optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: Conv2d(1->8, 3x3, pad=1) -> ReLU -> GlobalAvgPool -> Linear(8->10).
Training: Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(200, ceil(600000/n)), seed=1.
Weights exported as: magic(0x434E4E31), in_h,in_w,in_c, conv_out_c, kh,kw, num_classes; then float32 arrays in order:
W_conv[conv_out_c, in_c, kh, kw], b_conv[conv_out_c], W_fc[conv_out_c, num_classes], b_fc[num_classes]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 200
IN_H, IN_W, IN_C = 8, 8, 1
CONV_OUT_C, KH, KW = 8, 3, 3
NUM_CLASSES = 10
PAD = 1
OUT_H = IN_H + 2*PAD - KH + 1  # 8
OUT_W = IN_W + 2*PAD - KW + 1  # 8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Normalize to [0,1] (pixel counts 0..16)
    X = (X.astype(np.float32) / 16.0).reshape(n, IN_C, IN_H, IN_W)

    # Initialize weights
    # He initialization for conv
    fan_in = IN_C * KH * KW
    W_conv = (rng.normal(0, math.sqrt(2.0 / fan_in), (CONV_OUT_C, IN_C, KH, KW))).astype(np.float32)
    b_conv = np.zeros(CONV_OUT_C, np.float32)
    # Xavier for fc
    W_fc = (rng.uniform(-1, 1, (CONV_OUT_C, NUM_CLASSES)) * math.sqrt(6.0 / CONV_OUT_C)).astype(np.float32)
    b_fc = np.zeros(NUM_CLASSES, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: (B, 1, 8, 8)
        B = x.shape[0]
        # Conv with padding=1
        x_pad = np.pad(x, ((0,0),(0,0),(PAD,PAD),(PAD,PAD)), mode='constant')
        # im2col: (B, OUT_H, OUT_W, IN_C, KH, KW) -> (B*OUT_H*OUT_W, IN_C*KH*KW)
        # We'll use loops for simplicity (small sizes)
        conv_out = np.zeros((B, CONV_OUT_C, OUT_H, OUT_W), np.float32)
        for b in range(B):
            for c_out in range(CONV_OUT_C):
                for i in range(OUT_H):
                    for j in range(OUT_W):
                        window = x_pad[b, 0, i:i+KH, j:j+KW]
                        conv_out[b, c_out, i, j] = np.sum(window * W_conv[c_out, 0]) + b_conv[c_out]
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global average pooling
        gap = relu_out.mean(axis=(2,3))  # (B, CONV_OUT_C)
        # Linear
        logits = gap @ W_fc + b_fc
        return logits, gap, relu_out, conv_out

    def loss_and_grad(logits, y_batch):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        grad_logits = probs
        grad_logits[np.arange(B), y_batch] -= 1.0
        grad_logits /= B
        return loss, grad_logits.astype(np.float32)

    def backward(grad_logits, gap, relu_out, x):
        B = x.shape[0]
        # Linear grad
        grad_W_fc = gap.T @ grad_logits + L2 * W_fc
        grad_b_fc = grad_logits.sum(axis=0)
        grad_gap = grad_logits @ W_fc.T  # (B, CONV_OUT_C)
        # GlobalAvgPool grad
        grad_relu = grad_gap[:, :, None, None] / (OUT_H * OUT_W)  # (B, CONV_OUT_C, 1, 1)
        grad_relu = np.broadcast_to(grad_relu, (B, CONV_OUT_C, OUT_H, OUT_W))
        # ReLU grad
        grad_conv = grad_relu * (relu_out > 0)
        # Conv grad
        grad_W_conv = np.zeros_like(W_conv)
        grad_b_conv = np.zeros_like(b_conv)
        x_pad = np.pad(x, ((0,0),(0,0),(PAD,PAD),(PAD,PAD)), mode='constant')
        for b in range(B):
            for c_out in range(CONV_OUT_C):
                for i in range(OUT_H):
                    for j in range(OUT_W):
                        window = x_pad[b, 0, i:i+KH, j:j+KW]
                        g = grad_conv[b, c_out, i, j]
                        grad_W_conv[c_out, 0] += g * window
                        grad_b_conv[c_out] += g
        grad_W_conv += L2 * W_conv
        # grad_x not needed
        return [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch, y_batch = X[idx], y[idx]
            logits, gap, relu_out, conv_out = forward(x_batch)
            loss, grad_logits = loss_and_grad(logits, y_batch)
            grads = backward(grad_logits, gap, relu_out, x_batch)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x434E4E31  # "CNN1" little-endian
    header = struct.pack("<8i", magic, IN_H, IN_W, IN_C, CONV_OUT_C, KH, KW, NUM_CLASSES)
    # Flatten in order: W_conv (C_out, C_in, KH, KW), b_conv, W_fc (C_out, C), b_fc
    W_conv_flat = W_conv.astype("<f4").tobytes()
    b_conv_flat = b_conv.astype("<f4").tobytes()
    W_fc_flat = W_fc.astype("<f4").tobytes()
    b_fc_flat = b_fc.astype("<f4").tobytes()
    out = header + W_conv_flat + b_conv_flat + W_fc_flat + b_fc_flat
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes (8x8). Output: one byte class (0..9). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 32) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int in_h = hd[1], in_w = hd[2], in_c = hd[3];
    int conv_out_c = hd[4], kh = hd[5], kw = hd[6], num_classes = hd[7];
    if (in_h != 8 || in_w != 8 || in_c != 1 || conv_out_c != 8 || kh != 3 || kw != 3 || num_classes != 10) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    int pad = 1;
    int out_h = in_h + 2*pad - kh + 1; // 8
    int out_w = in_w + 2*pad - kw + 1; // 8

    size_t expected = 32
        + (size_t)conv_out_c * in_c * kh * kw * sizeof(float)
        + (size_t)conv_out_c * sizeof(float)
        + (size_t)conv_out_c * num_classes * sizeof(float)
        + (size_t)num_classes * sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: %ld vs %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(wb + 32);
    const float *W_conv = p; p += conv_out_c * in_c * kh * kw;
    const float *b_conv = p; p += conv_out_c;
    const float *W_fc = p; p += conv_out_c * num_classes;
    const float *b_fc = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * conv_out_c * out_h * out_w);
    float *gap = malloc(sizeof(float) * conv_out_c);
    float *logits = malloc(sizeof(float) * num_classes);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Normalize input to [0,1] (divide by 16)
        float input[8][8];
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                input[r][c] = xi[r*8 + c] / 16.0f;

        // Conv + ReLU
        for (int c_out = 0; c_out < conv_out_c; c_out++) {
            for (int oh = 0; oh < out_h; oh++) {
                for (int ow = 0; ow < out_w; ow++) {
                    float sum = b_conv[c_out];
                    for (int kh_i = 0; kh_i < kh; kh_i++) {
                        int ih = oh + kh_i - pad;
                        for (int kw_i = 0; kw_i < kw; kw_i++) {
                            int iw = ow + kw_i - pad;
                            if (ih >= 0 && ih < 8 && iw >= 0 && iw < 8) {
                                float w = W_conv[((c_out * in_c + 0) * kh + kh_i) * kw + kw_i];
                                sum += input[ih][iw] * w;
                            }
                        }
                    }
                    conv_out[(c_out * out_h + oh) * out_w + ow] = sum > 0 ? sum : 0;
                }
            }
        }

        // Global average pooling
        for (int c_out = 0; c_out < conv_out_c; c_out++) {
            float sum = 0;
            for (int oh = 0; oh < out_h; oh++)
                for (int ow = 0; ow < out_w; ow++)
                    sum += conv_out[(c_out * out_h + oh) * out_w + ow];
            gap[c_out] = sum / (out_h * out_w);
        }

        // Linear
        for (int c = 0; c < num_classes; c++) {
            float sum = b_fc[c];
            for (int c_out = 0; c_out < conv_out_c; c_out++)
                sum += gap[c_out] * W_fc[c_out * num_classes + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < num_classes; c++)
            if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```