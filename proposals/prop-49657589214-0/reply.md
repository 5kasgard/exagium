```hypothesis
We propose a tiny CNN family "label-cnn" that treats the 8x8 digit as an image, using a single 3x3 convolutional layer with 8 filters, ReLU, and a fully connected output layer. This captures local spatial patterns better than linear models, improving accuracy over label-linear while remaining fast due to small filter count. If dev accuracy does not exceed 0.965, the approach fails.
```

```python
"""label-cnn: tiny CNN for 8x8 optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: per-pixel z-score -> 3x3 conv (8 filters, pad=1) -> ReLU -> FC(10).
Exported weights: magic 0x434E4E31, d, H, C; float32 mean[d], std[d], conv_w[H][3][3], conv_b[H], fc_w[H*64][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
H = 8  # number of conv filters
KERNEL = 3
PAD = 1
STRIDE = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(images, kh, kw, pad, stride):
    """images: (N, H, W) -> cols: (N*OH*OW, kh*kw)"""
    N, H, W = images.shape
    OH = (H + 2 * pad - kh) // stride + 1
    OW = (W + 2 * pad - kw) // stride + 1
    padded = np.pad(images, ((0, 0), (pad, pad), (pad, pad)), mode='constant')
    cols = np.zeros((N * OH * OW, kh * kw), dtype=np.float32)
    idx = 0
    for n in range(N):
        for oh in range(OH):
            for ow in range(OW):
                h_start = oh * stride
                w_start = ow * stride
                patch = padded[n, h_start:h_start + kh, w_start:w_start + kw]
                cols[idx] = patch.ravel()
                idx += 1
    return cols, OH, OW


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    assert d == 64
    rng = np.random.default_rng(SEED)

    # per-pixel normalization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = ((X - mean) / std).astype(np.float32).reshape(-1, 8, 8)

    # parameters
    fan_in = KERNEL * KERNEL
    conv_w = (rng.normal(0, math.sqrt(2.0 / fan_in), (H, KERNEL, KERNEL))).astype(np.float32)
    conv_b = np.zeros(H, dtype=np.float32)
    fc_in = H * 8 * 8  # 8x8 output with pad=1
    fc_w = (rng.uniform(-1, 1, (fc_in, C)) * math.sqrt(6.0 / fc_in)).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_norm.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]  # (b, 8, 8)
            yy = y[idx]
            b = x.shape[0]

            # forward
            cols, OH, OW = im2col(x, KERNEL, KERNEL, PAD, STRIDE)  # (b*64, 9)
            conv_out = cols @ conv_w.reshape(-1, H) + conv_b  # (b*64, H)
            relu = np.maximum(conv_out, 0)
            flat = relu.reshape(b, -1)  # (b, H*64)
            logits = flat @ fc_w + fc_b  # (b, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = (probs / b).astype(np.float32)

            # backward
            grad_fc_w = flat.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_flat = grad_logits @ fc_w.T  # (b, H*64)
            grad_relu = grad_flat.reshape(-1, H) * (conv_out > 0)
            grad_conv_w = cols.T @ grad_relu + L2 * conv_w.reshape(-1, H)
            grad_conv_b = grad_relu.sum(axis=0)

            grads = [grad_conv_w.reshape(H, KERNEL, KERNEL), grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t = 1  # we don't track global step across batches for simplicity; use fixed bias correction
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<4i", magic, d, H, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N */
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
    if (d != 64 || H != 8 || C != 10) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16
        + (long)d * 4 * 2                  // mean, std
        + (long)H * 3 * 3 * 4              // conv_w
        + (long)H * 4                      // conv_b
        + (long)H * 64 * C * 4             // fc_w
        + (long)C * 4;                     // fc_b
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *mean = ptr; ptr += d;
    const float *std = ptr; ptr += d;
    const float *conv_w = ptr; ptr += H * 3 * 3;
    const float *conv_b = ptr; ptr += H;
    const float *fc_w = ptr; ptr += H * 64 * C;
    const float *fc_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *img = malloc(8 * 8 * sizeof(float));
    float *col = malloc(64 * 9 * sizeof(float));
    float *conv_out = malloc(64 * H * sizeof(float));
    float *flat = malloc(H * 64 * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize and reshape to 8x8
        for (int p = 0; p < 64; p++) {
            img[p] = (xi[p] - mean[p]) / std[p];
        }

        // im2col for 3x3 kernel, pad=1, stride=1 -> 8x8 output positions
        int col_idx = 0;
        for (int oh = 0; oh < 8; oh++) {
            for (int ow = 0; ow < 8; ow++) {
                for (int kh = 0; kh < 3; kh++) {
                    for (int kw = 0; kw < 3; kw++) {
                        int ih = oh + kh - 1;
                        int iw = ow + kw - 1;
                        float val = 0.0f;
                        if (ih >= 0 && ih < 8 && iw >= 0 && iw < 8) {
                            val = img[ih * 8 + iw];
                        }
                        col[col_idx * 9 + kh * 3 + kw] = val;
                    }
                }
                col_idx++;
            }
        }

        // convolution: col (64,9) @ conv_w (9,H) -> (64,H)
        for (int h = 0; h < H; h++) {
            const float *w = conv_w + h * 9;
            for (int p = 0; p < 64; p++) {
                float sum = conv_b[h];
                for (int kk = 0; kk < 9; kk++) {
                    sum += col[p * 9 + kk] * w[kk];
                }
                conv_out[p * H + h] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // flatten conv_out (already 64*H)
        memcpy(flat, conv_out, 64 * H * sizeof(float));

        // fully connected
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int j = 0; j < H * 64; j++) {
                sum += flat[j] * fc_w[j * C + c];
            }
            scores[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(img); free(col); free(conv_out); free(flat); free(scores);
    return 0;
}
```