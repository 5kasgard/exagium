```hypothesis
Family: label-tinycnn. A tiny CNN with one 3x3 convolution (8 channels, padding 1), ReLU, global average pooling, and a linear layer. The 8x8 digit images have local spatial structure that a linear model ignores; a small convolutional layer captures this with minimal parameters (298 floats) and low inference cost. If dev accuracy does not exceed label-linear's 0.9613, the hypothesis fails.
```

```python
"""label-tinycnn: tiny CNN for 8x8 optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: input 8x8x1 -> conv3x3 (8 ch, pad=1) -> ReLU -> global avg pool -> linear 10.
Exported weights: magic 0x54494E59, header, per-pixel mean/std, conv kernel/bias, linear weight/bias."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

KH, KW, OUT_C = 3, 3, 8
IN_H, IN_W, IN_C = 8, 8, 1
NUM_CLASSES = 10
MAGIC = 0x54494E59  # "TINY"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kh, kw, pad):
    """x: (B, C, H, W) -> patches: (B*H_out*W_out, C*kh*kw)"""
    B, C, H, W = x.shape
    H_out = H + 2*pad - kh + 1
    W_out = W + 2*pad - kw + 1
    x_pad = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='constant')
    patches = np.lib.stride_tricks.sliding_window_view(x_pad, (kh, kw), axis=(2,3))
    patches = patches.reshape(B, C, H_out, W_out, kh*kw)
    patches = patches.transpose(0, 2, 3, 1, 4).reshape(B*H_out*W_out, C*kh*kw)
    return patches, H_out, W_out

def col2im(col, B, C, H, W, kh, kw, pad, H_out, W_out):
    """col: (B*H_out*W_out, C*kh*kw) -> grad_x: (B, C, H, W)"""
    col = col.reshape(B, H_out, W_out, C, kh, kw).transpose(0, 3, 1, 2, 4, 5)
    grad_x_pad = np.zeros((B, C, H + 2*pad, W + 2*pad), dtype=col.dtype)
    np.add.at(grad_x_pad, (slice(None), slice(None),
                           np.arange(H_out)[:,None,None] + np.arange(kh)[None,:,None],
                           np.arange(W_out)[None,None,:] + np.arange(kw)[None,None,:]),
              col)
    return grad_x_pad[:, :, pad:pad+H, pad:pad+W]

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    assert d == 64 and card["classes"] == 10

    rng = np.random.default_rng(SEED)

    # per-pixel normalization
    pixel_mean = X.mean(axis=0, dtype=np.float64)
    pixel_std = X.std(axis=0, dtype=np.float64)
    pixel_std[pixel_std == 0] = 1.0
    X_norm = ((X - pixel_mean) / pixel_std).astype(np.float32).reshape(n, IN_C, IN_H, IN_W)

    # parameters
    fan_in = IN_C * KH * KW
    conv_kernel = (rng.normal(0, math.sqrt(2.0 / fan_in), (OUT_C, fan_in)).astype(np.float32))
    conv_bias = np.zeros(OUT_C, np.float32)
    linear_weight = (rng.normal(0, math.sqrt(2.0 / OUT_C), (NUM_CLASSES, OUT_C)).astype(np.float32))
    linear_bias = np.zeros(NUM_CLASSES, np.float32)

    params = [conv_kernel, conv_bias, linear_weight, linear_bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X_norm[idx]          # (B, 1, 8, 8)
            y_batch = y[idx]               # (B,)
            B = len(idx)

            # forward
            patches, H_out, W_out = im2col(x_batch, KH, KW, pad=1)  # (B*64, 9)
            conv_out = patches @ conv_kernel.T + conv_bias            # (B*64, 8)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.reshape(B, H_out, W_out, OUT_C).mean(axis=(1,2))  # (B, 8)
            logits = pool_out @ linear_weight.T + linear_bias         # (B, 10)

            # loss gradient (cross-entropy)
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), y_batch] -= 1.0
            dlogits = (probs / B).astype(np.float32)   # (B, 10)

            # backward linear
            dlinear_weight = dlogits.T @ pool_out + L2 * linear_weight   # (10, 8)
            dlinear_bias = dlogits.sum(axis=0)
            dpool_out = dlogits @ linear_weight                            # (B, 8)

            # backward pool (global average)
            drelu_out = dpool_out[:, None, None, :] / (H_out * W_out)     # (B, 1, 1, 8)
            drelu_out = np.broadcast_to(drelu_out, (B, H_out, W_out, OUT_C))
            drelu_out = drelu_out.reshape(B * H_out * W_out, OUT_C)

            # backward ReLU
            drelu_out[conv_out <= 0] = 0

            # backward conv
            dconv_kernel = drelu_out.T @ patches + L2 * conv_kernel       # (8, 9)
            dconv_bias = drelu_out.sum(axis=0)
            dpatches = drelu_out @ conv_kernel                            # (B*64, 9)
            # no need to backprop to input

            grads = [dconv_kernel, dconv_bias, dlinear_weight, dlinear_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # header: magic, in_h, in_w, in_c, kh, kw, out_c, num_classes (8 uint32)
    header = struct.pack("<8I", MAGIC, IN_H, IN_W, IN_C, KH, KW, OUT_C, NUM_CLASSES)
    body = (pixel_mean.astype("<f4").tobytes() +
            pixel_std.astype("<f4").tobytes() +
            conv_kernel.astype("<f4").tobytes() +
            conv_bias.astype("<f4").tobytes() +
            linear_weight.astype("<f4").tobytes() +
            linear_bias.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 pixels). Output record: 1 byte (class 0..9).
 * Weights format: see train.py. */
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

    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x54494E59) { fprintf(stderr, "bad magic\n"); return 3; }
    int in_h = hdr[1], in_w = hdr[2], in_c = hdr[3];
    int kh = hdr[4], kw = hdr[5], out_c = hdr[6], num_classes = hdr[7];
    if (in_h != 8 || in_w != 8 || in_c != 1 || kh != 3 || kw != 3 || out_c != 8 || num_classes != 10) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }

    float *ptr = (float *)(hdr + 8);
    float *pixel_mean = ptr; ptr += 64;
    float *pixel_std  = ptr; ptr += 64;
    float *conv_kernel = ptr; ptr += out_c * in_c * kh * kw;  // 8*9=72
    float *conv_bias   = ptr; ptr += out_c;                   // 8
    float *linear_weight = ptr; ptr += num_classes * out_c;   // 10*8=80
    float *linear_bias   = ptr; ptr += num_classes;           // 10

    size_t expected = 32 + (64+64+72+8+80+10)*sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(out_c * in_h * in_w * sizeof(float));
    float *pool_out = malloc(out_c * sizeof(float));
    float *logits = malloc(num_classes * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // normalize input to float[8][8]
        float input[8][8];
        for (int p = 0; p < 64; p++) {
            int r = p / 8, c = p % 8;
            input[r][c] = (xi[p] - pixel_mean[p]) / pixel_std[p];
        }

        // convolution with padding=1, stride=1 -> 8x8x8
        for (int oc = 0; oc < out_c; oc++) {
            for (int oh = 0; oh < in_h; oh++) {
                for (int ow = 0; ow < in_w; ow++) {
                    float sum = conv_bias[oc];
                    for (int khh = 0; khh < kh; khh++) {
                        int ih = oh + khh - 1;
                        for (int kww = 0; kww < kw; kww++) {
                            int iw = ow + kww - 1;
                            if (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w) {
                                float w = conv_kernel[oc * (in_c*kh*kw) + khh * kw + kww];
                                sum += input[ih][iw] * w;
                            }
                        }
                    }
                    conv_out[oc * in_h * in_w + oh * in_w + ow] = sum;
                }
            }
        }

        // ReLU + global average pool
        for (int oc = 0; oc < out_c; oc++) {
            float sum = 0.0f;
            for (int oh = 0; oh < in_h; oh++) {
                for (int ow = 0; ow < in_w; ow++) {
                    float v = conv_out[oc * in_h * in_w + oh * in_w + ow];
                    if (v > 0) sum += v;
                }
            }
            pool_out[oc] = sum / (in_h * in_w);
        }

        // linear layer
        for (int c = 0; c < num_classes; c++) {
            float sum = linear_bias[c];
            for (int oc = 0; oc < out_c; oc++) {
                sum += pool_out[oc] * linear_weight[c * out_c + oc];
            }
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < num_classes; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```