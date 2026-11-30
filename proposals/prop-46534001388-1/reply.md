```hypothesis
Family: label-tinycnn. A tiny convolutional network (3x3 conv, 8 filters, ReLU, global flatten, linear) exploits the 8x8 spatial structure of optdigits. It should surpass label-linear (0.9613) by capturing local pixel interactions while staying fast (≈10k ops/item). If dev accuracy ≤0.9613 or instructions/item >2× label-linear, the hypothesis fails.
```

```python
"""label-tinycnn: tiny CNN for 8x8 ordinal inputs. python3 -s -P train.py card.json train.in train.key weights.bin"""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
CONV_FILTERS, KERNEL = 8, 3
MAGIC = 0x434E4E31  # 'CNN1' little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kh, kw):  # x: (N, H, W) -> (N*H*W, kh*kw) with zero padding
    N, H, W = x.shape
    pad_h, pad_w = kh // 2, kw // 2
    xp = np.pad(x, ((0,0),(pad_h,pad_h),(pad_w,pad_w)), mode='constant')
    cols = np.zeros((N, H, W, kh*kw), dtype=np.float32)
    for i in range(kh):
        for j in range(kw):
            cols[:, :, :, i*kw+j] = xp[:, i:i+H, j:j+W]
    return cols.reshape(-1, kh*kw)

def col2im(cols, N, H, W, kh, kw):  # inverse of im2col for gradient
    pad_h, pad_w = kh // 2, kw // 2
    xp_grad = np.zeros((N, H+2*pad_h, W+2*pad_w), dtype=np.float32)
    cols = cols.reshape(N, H, W, kh*kw)
    for i in range(kh):
        for j in range(kw):
            xp_grad[:, i:i+H, j:j+W] += cols[:, :, :, i*kw+j]
    return xp_grad[:, pad_h:pad_h+H, pad_w:pad_w+W]

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]  # 64
    assert d == 64
    rng = np.random.default_rng(SEED)

    # per-pixel normalization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = ((X - mean) / std).astype(np.float32).reshape(-1, 8, 8)

    # init parameters
    # conv: (H, 3, 3)
    fan_in = KERNEL * KERNEL
    conv_w = (rng.uniform(-1, 1, (CONV_FILTERS, KERNEL, KERNEL)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
    conv_b = np.zeros(CONV_FILTERS, np.float32)
    # fc: (H*8*8, C)
    fc_in = CONV_FILTERS * 8 * 8
    fc_w = (rng.uniform(-1, 1, (fc_in, C)) * math.sqrt(6.0 / fc_in)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X_norm.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_norm[idx]  # (B, 8, 8)
            yy = y[idx]
            B = x.shape[0]

            # forward
            # conv
            cols = im2col(x, KERNEL, KERNEL)  # (B*64, 9)
            conv_out = cols @ conv_w.reshape(CONV_FILTERS, -1).T + conv_b  # (B*64, H)
            conv_out = conv_out.reshape(B, 8, 8, CONV_FILTERS)
            relu_out = np.maximum(conv_out, 0)
            flat = relu_out.reshape(B, -1)  # (B, 512)
            logits = flat @ fc_w + fc_b  # (B, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, C)

            # backward fc
            grad_fc_w = flat.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_flat = grad_logits @ fc_w.T  # (B, 512)

            # backward relu
            grad_relu = grad_flat.reshape(B, 8, 8, CONV_FILTERS) * (conv_out > 0)

            # backward conv
            grad_conv_out = grad_relu.reshape(B*64, CONV_FILTERS)
            grad_conv_w = cols.T @ grad_conv_out  # (9, H)
            grad_conv_w = grad_conv_w.T.reshape(CONV_FILTERS, KERNEL, KERNEL) + L2 * conv_w
            grad_conv_b = grad_conv_out.sum(axis=0)
            grad_cols = grad_conv_out @ conv_w.reshape(CONV_FILTERS, -1)  # (B*64, 9)
            # no need to propagate to input

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t = ep * (n // BATCH) + (s // BATCH) + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<4i", MAGIC, d, CONV_FILTERS, C)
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
/* label-tinycnn inference: ./infer weights.bin in.rec N */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || H != 8 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *conv_w = std + d;                    // H * 3 * 3
    const float *conv_b = conv_w + H * 3 * 3;         // H
    const float *fc_w   = conv_b + H;                 // (H*8*8) * C
    const float *fc_b   = fc_w + H * 8 * 8 * C;       // C

    long expected = 16 + 4L * (d + d + H*3*3 + H + H*8*8*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_f[64];
    float conv_out[8][8][8];   // H=8, 8x8
    float flat[512];
    float scores[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) in_f[j] = (xi[j] - mean[j]) / std[j];

        // conv + relu
        for (int h = 0; h < H; h++) {
            for (int y = 0; y < 8; y++) {
                for (int x_ = 0; x_ < 8; x_++) {
                    float sum = conv_b[h];
                    for (int dy = -1; dy <= 1; dy++) {
                        int yy = y + dy;
                        if (yy < 0 || yy >= 8) continue;
                        for (int dx = -1; dx <= 1; dx++) {
                            int xx = x_ + dx;
                            if (xx < 0 || xx >= 8) continue;
                            float w = conv_w[h * 9 + (dy+1)*3 + (dx+1)];
                            sum += in_f[yy * 8 + xx] * w;
                        }
                    }
                    conv_out[h][y][x_] = sum > 0 ? sum : 0;
                }
            }
        }

        // flatten
        int idx = 0;
        for (int h = 0; h < H; h++)
            for (int y = 0; y < 8; y++)
                for (int x_ = 0; x_ < 8; x_++)
                    flat[idx++] = conv_out[h][y][x_];

        // linear
        for (int c = 0; c < C; c++) {
            float s = fc_b[c];
            for (int k = 0; k < 512; k++) s += flat[k] * fc_w[k * C + c];
            scores[c] = s;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```