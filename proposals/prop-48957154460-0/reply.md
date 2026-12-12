```hypothesis
Family: label-cnn (tiny convolutional network).  
Why: 8×8 digit images have local spatial structure; a 3×3 convolution with 8 filters captures strokes better than fully-connected layers, giving higher accuracy than linear models with similar parameter count.  
Failure: If dev accuracy ≤ 0.9613 (label-linear) or inference cost exceeds label-linear by >2×.
```

```python
import json, math, struct, sys, os
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
CONV_FILTERS = 8
KERNEL = 3
PADDING = 1

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def im2col(images, kernel=3, padding=1):
    n, H, W = images.shape
    assert H == W == 8
    out_h = H + 2*padding - kernel + 1
    out_w = W + 2*padding - kernel + 1
    assert out_h == 8 and out_w == 8
    padded = np.pad(images, ((0,0),(padding,padding),(padding,padding)), mode='constant')
    strides = padded.strides
    patches = np.lib.stride_tricks.as_strided(padded,
        shape=(n, out_h, out_w, kernel, kernel),
        strides=(strides[0], strides[1], strides[2], strides[1], strides[2]),
        writeable=False)
    return patches.reshape(n, out_h*out_w, kernel*kernel)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    n, d = X.shape
    assert d == 64
    C = card["classes"]
    assert C == 10

    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std
    X_img = X_norm.reshape(n, 8, 8).astype(np.float32)

    patches = im2col(X_img)

    rng = np.random.default_rng(SEED)
    W_conv = (rng.uniform(-1, 1, (9, CONV_FILTERS)) * math.sqrt(6.0 / 9)).astype(np.float32)
    b_conv = np.zeros(CONV_FILTERS, np.float32)
    fc_in = 64 * CONV_FILTERS
    W_fc = (rng.uniform(-1, 1, (fc_in, C)) * math.sqrt(6.0 / fc_in)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            batch_patches = patches[idx]
            batch_y = y[idx]
            b = len(idx)

            conv_out = batch_patches @ W_conv + b_conv
            relu_out = np.maximum(conv_out, 0)
            flat = relu_out.reshape(b, -1)
            scores = flat @ W_fc + b_fc

            max_scores = scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores - max_scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(b), batch_y] -= 1.0
            grad_scores = probs / b

            grad_W_fc = flat.T @ grad_scores + L2 * W_fc
            grad_b_fc = grad_scores.sum(axis=0)
            grad_flat = grad_scores @ W_fc.T

            grad_relu = grad_flat.reshape(b, 64, CONV_FILTERS)
            grad_relu[relu_out == 0] = 0

            patches_flat = batch_patches.reshape(-1, 9)
            grad_relu_flat = grad_relu.reshape(-1, CONV_FILTERS)
            grad_W_conv = patches_flat.T @ grad_relu_flat + L2 * W_conv
            grad_b_conv = grad_relu_flat.sum(axis=0)

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x434E4E31
    out = struct.pack("<4i", magic, d, CONV_FILTERS, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64) { fprintf(stderr, "expected d=64, got %d\n", d); return 3; }
    long expected = 16 + (long)d * 4 * 2 + 9L * H * 4 + H * 4 + 64L * H * C * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *conv_W = std + d;
    const float *conv_b = conv_W + 9 * H;
    const float *fc_W = conv_b + H;
    const float *fc_b = fc_W + 64 * H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *input = malloc(64 * sizeof(float));
    float *conv_out = malloc(64 * H * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            input[j] = (xi[j] - mean[j]) / std[j];
        }
        for (int f = 0; f < H; f++) {
            for (int oy = 0; oy < 8; oy++) {
                for (int ox = 0; ox < 8; ox++) {
                    float acc = conv_b[f];
                    for (int ky = 0; ky < 3; ky++) {
                        for (int kx = 0; kx < 3; kx++) {
                            int iy = oy + ky - 1;
                            int ix = ox + kx - 1;
                            if (iy >= 0 && iy < 8 && ix >= 0 && ix < 8) {
                                float w = conv_W[(ky * 3 + kx) * H + f];
                                acc += input[iy * 8 + ix] * w;
                            }
                        }
                    }
                    conv_out[f * 64 + oy * 8 + ox] = acc > 0 ? acc : 0;
                }
            }
        }
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int idx = 0; idx < 64 * H; idx++) {
                acc += conv_out[idx] * fc_W[idx * C + c];
            }
            scores[c] = acc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```