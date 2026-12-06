```hypothesis
Propose "label-tiny-cnn": a tiny CNN with one 3x3 convolutional layer (4 filters, padding 1), ReLU, global average pooling, and a linear classifier. The 8x8 digit images have strong spatial structure that linear models ignore; a small CNN exploits this with minimal parameters (~90) and compute. Training uses Adam on normalized pixels (0..1). If dev accuracy does not exceed 0.965, the spatial inductive bias is insufficient at this resolution.
```

```python
import json, math, struct, sys
import numpy as np

CONV_FILTERS = 4
KERNEL_SIZE = 3
LR = 0.01
BATCH = 64
EPOCHS = 50
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kh, kw, padding=1):
    batch, channels, H, W = x.shape
    x_padded = np.pad(x, ((0,0),(0,0),(padding,padding),(padding,padding)), mode='constant')
    from numpy.lib.stride_tricks import sliding_window_view
    windows = sliding_window_view(x_padded, (kh, kw), axis=(2,3))
    cols = windows.reshape(batch, channels * kh * kw, H * W).transpose(0, 2, 1)
    return cols

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    X = X.astype(np.float32) / 16.0
    X = X.reshape(n, 1, 8, 8)
    rng = np.random.default_rng(SEED)
    fan_in = 1 * KERNEL_SIZE * KERNEL_SIZE
    W_conv = rng.normal(0, math.sqrt(2.0 / fan_in), (CONV_FILTERS, 1, KERNEL_SIZE, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(CONV_FILTERS, np.float32)
    fan_in_lin = CONV_FILTERS
    W_lin = rng.normal(0, math.sqrt(2.0 / fan_in_lin), (C, CONV_FILTERS)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    W_conv_flat = W_conv.reshape(CONV_FILTERS, -1).T
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            batch = x_batch.shape[0]
            cols = im2col(x_batch, KERNEL_SIZE, KERNEL_SIZE, padding=1)
            conv_out_flat = cols @ W_conv_flat + b_conv
            conv_out = conv_out_flat.transpose(0, 2, 1).reshape(batch, CONV_FILTERS, 8, 8)
            conv_out_relu = np.maximum(conv_out, 0)
            pooled = conv_out_relu.mean(axis=(2,3))
            logits = pooled @ W_lin.T + b_lin
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(batch), y_batch] -= 1.0
            grad_logits /= batch
            grad_W_lin = grad_logits.T @ pooled
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_lin
            grad_conv_out = grad_pooled[:, :, None, None] / 64.0
            grad_conv_out = np.broadcast_to(grad_conv_out, (batch, CONV_FILTERS, 8, 8))
            grad_conv_out[conv_out_relu == 0] = 0
            grad_conv_out_flat = grad_conv_out.transpose(0, 2, 3, 1).reshape(batch, 64, CONV_FILTERS)
            grad_W_conv_flat = np.sum(np.matmul(cols.transpose(0,2,1), grad_conv_out_flat), axis=0)
            grad_W_conv = grad_W_conv_flat.T.reshape(CONV_FILTERS, 1, KERNEL_SIZE, KERNEL_SIZE)
            grad_b_conv = np.sum(grad_conv_out, axis=(0,2,3))
            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
            W_conv_flat = W_conv.reshape(CONV_FILTERS, -1).T
    magic = 0x434E4E54
    header = struct.pack("<7I", magic, 1, 8, 8, CONV_FILTERS, KERNEL_SIZE, C)
    data = header
    data += W_conv.astype("<f4").tobytes()
    data += b_conv.astype("<f4").tobytes()
    data += W_lin.astype("<f4").tobytes()
    data += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(data)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 28 || hd[0] != 0x434E4E54) { fprintf(stderr, "bad weights\n"); return 3; }
    int in_channels = hd[1], in_h = hd[2], in_w = hd[3];
    int conv_filters = hd[4], kernel_size = hd[5], num_classes = hd[6];
    if (in_channels != 1 || in_h != 8 || in_w != 8 || kernel_size != 3 || conv_filters != 4 || num_classes != 10) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    size_t expected = 28 + 4 * (conv_filters * in_channels * kernel_size * kernel_size +
                                conv_filters +
                                num_classes * conv_filters +
                                num_classes);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *p = (float *)(hd + 7);
    float *W_conv = p; p += conv_filters * in_channels * kernel_size * kernel_size;
    float *b_conv = p; p += conv_filters;
    float *W_lin = p; p += num_classes * conv_filters;
    float *b_lin = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * conv_filters * 8 * 8);
    float *pooled = malloc(sizeof(float) * conv_filters);
    float *logits = malloc(sizeof(float) * num_classes);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int f = 0; f < conv_filters; f++) {
            for (int y = 0; y < 8; y++) {
                for (int x_ = 0; x_ < 8; x_++) {
                    float val = b_conv[f];
                    for (int ky = 0; ky < 3; ky++) {
                        for (int kx = 0; kx < 3; kx++) {
                            int iy = y + ky - 1;
                            int ix = x_ + kx - 1;
                            if (iy >= 0 && iy < 8 && ix >= 0 && ix < 8) {
                                float pixel = xi[iy * 8 + ix] / 16.0f;
                                int w_idx = f * 9 + ky * 3 + kx;
                                val += pixel * W_conv[w_idx];
                            }
                        }
                    }
                    conv_out[f * 64 + y * 8 + x_] = val > 0 ? val : 0;
                }
            }
        }
        for (int f = 0; f < conv_filters; f++) {
            float sum = 0;
            for (int idx = 0; idx < 64; idx++) sum += conv_out[f * 64 + idx];
            pooled[f] = sum / 64.0f;
        }
        for (int c = 0; c < num_classes; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < conv_filters; f++) sum += pooled[f] * W_lin[c * conv_filters + f];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < num_classes; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```