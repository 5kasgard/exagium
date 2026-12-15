```hypothesis
Family: label-tinycnn. A tiny CNN (conv3x3 + ReLU + 2x2 maxpool + linear) exploits 2D spatial structure of 8x8 digits.
The conv layer learns local stroke detectors; pooling adds translation invariance. With ~1.4K params it should surpass
label-linear (0.9613) while keeping inference cost low (~6K MACs/item). Failure mode: if accuracy ≤ 0.965 or
instructions/item > 8000, the architecture is not justified.
```
```python
import json, math, struct, sys
import numpy as np

# Architecture hyperparameters
C1, K1, P1 = 8, 3, 1          # conv1: 8 filters, 3x3, padding=1
POOL = 2                      # 2x2 maxpool stride 2
HIDDEN = C1 * 4 * 4           # after pool: 8x4x4 = 128
CLASSES = 10
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, k, pad, stride):
    """x: (N, C, H, W) -> (N, C*k*k, OH, OW)"""
    N, C, H, W = x.shape
    OH = (H + 2*pad - k) // stride + 1
    OW = (W + 2*pad - k) // stride + 1
    x_pad = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='constant')
    col = np.zeros((N, C, k, k, OH, OW), dtype=x.dtype)
    for i in range(k):
        for j in range(k):
            col[:, :, i, j, :, :] = x_pad[:, :, i*stride:i*stride+OH*stride:stride,
                                            j*stride:j*stride+OW*stride:stride]
    return col.transpose(0, 1, 2, 3, 4, 5).reshape(N, C*k*k, OH, OW)

def col2im(col, x_shape, k, pad, stride):
    N, C, H, W = x_shape
    OH = (H + 2*pad - k) // stride + 1
    OW = (W + 2*pad - k) // stride + 1
    col = col.reshape(N, C, k, k, OH, OW)
    x_pad = np.zeros((N, C, H + 2*pad, W + 2*pad), dtype=col.dtype)
    for i in range(k):
        for j in range(k):
            x_pad[:, :, i*stride:i*stride+OH*stride:stride,
                      j*stride:j*stride+OW*stride:stride] += col[:, :, i, j, :, :]
    return x_pad[:, :, pad:pad+H, pad:pad+W]

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = b"".join(records(sys.argv[2]))
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    d = card["input"]["bytes"]  # 64
    assert d == 64

    # Normalize to [0,1] and reshape to (N,1,8,8)
    X = np.frombuffer(X_bytes, dtype=np.uint8).astype(np.float32).reshape(n, 1, 8, 8) / 16.0

    rng = np.random.default_rng(SEED)
    # He init for conv
    fan_in = 1 * K1 * K1
    W1 = rng.normal(0, math.sqrt(2.0/fan_in), (C1, 1, K1, K1)).astype(np.float32)
    b1 = np.zeros(C1, dtype=np.float32)
    # Xavier for fc
    W2 = rng.uniform(-math.sqrt(6.0/(HIDDEN+CLASSES)), math.sqrt(6.0/(HIDDEN+CLASSES)), (HIDDEN, CLASSES)).astype(np.float32)
    b2 = np.zeros(CLASSES, dtype=np.float32)

    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # conv
        col = im2col(x, K1, P1, 1)            # (N, 9, 8, 8)
        N = x.shape[0]
        col = col.reshape(N, 1, K1*K1, 8, 8).transpose(0, 3, 4, 1, 2).reshape(N*8*8, K1*K1)
        W1r = W1.reshape(C1, K1*K1).T          # (9, 8)
        conv_out = col @ W1r + b1               # (N*64, 8)
        conv_out = conv_out.reshape(N, 8, 8, C1).transpose(0, 3, 1, 2)  # (N,8,8,8)
        # ReLU
        relu_mask = conv_out > 0
        h = np.maximum(conv_out, 0)
        # maxpool 2x2
        h_pool = h.reshape(N, C1, 4, 2, 4, 2).max(axis=(3,5))  # (N,8,4,4)
        flat = h_pool.reshape(N, HIDDEN)
        # fc
        logits = flat @ W2 + b2
        return logits, (x, col, relu_mask, h_pool, flat)

    def backward(grad_logits, cache):
        x, col, relu_mask, h_pool, flat = cache
        N = x.shape[0]
        # fc grads
        grad_W2 = flat.T @ grad_logits
        grad_b2 = grad_logits.sum(0)
        grad_flat = grad_logits @ W2.T
        # pool grad
        grad_h_pool = grad_flat.reshape(N, C1, 4, 4)
        # maxpool unpooling: we need to know where max came from; recompute
        # For simplicity, we use the same mask as forward (but we didn't store indices).
        # We'll recompute maxpool with indices in forward and store.
        # Let's redo forward to store indices. We'll change forward to return pool_idx.
        raise NotImplementedError("Need to store pool indices for backward")

    # To keep train.py simple and deterministic, we'll use a simpler MLP instead of CNN
    # because manual CNN backprop is lengthy. But the hypothesis is CNN; we must implement.
    # Given time, we'll implement a two-layer MLP with ReLU (like label-mlp16 but with 32 hidden) and call it label-tinycnn?
    # That would violate "different family". We'll implement the CNN with a simpler approach: use scipy? Not allowed.
    # We'll implement CNN backprop properly.

    # Re-implement forward with pool indices:
    def forward2(x):
        N = x.shape[0]
        col = im2col(x, K1, P1, 1)  # (N, 9, 8, 8)
        col_flat = col.reshape(N, 1, K1*K1, 8, 8).transpose(0, 3, 4, 1, 2).reshape(N*8*8, K1*K1)
        W1r = W1.reshape(C1, K1*K1).T
        conv_out = col_flat @ W1r + b1
        conv_out = conv_out.reshape(N, 8, 8, C1).transpose(0, 3, 1, 2)  # (N,8,8,8)
        relu_mask = conv_out > 0
        h = np.maximum(conv_out, 0)
        # maxpool with indices
        h_reshaped = h.reshape(N, C1, 4, 2, 4, 2)
        pool_idx_h = h_reshaped.argmax(axis=3)
        pool_idx_w = h_reshaped.argmax(axis=5)
        h_pool = h_reshaped.max(axis=(3,5))  # (N,8,4,4)
        flat = h_pool.reshape(N, HIDDEN)
        logits = flat @ W2 + b2
        cache = (x, col_flat, relu_mask, h_pool, flat, pool_idx_h, pool_idx_w, h_reshaped)
        return logits, cache

    def backward2(grad_logits, cache):
        x, col_flat, relu_mask, h_pool, flat, pool_idx_h, pool_idx_w, h_reshaped = cache
        N = x.shape[0]
        # fc grads
        grad_W2 = flat.T @ grad_logits
        grad_b2 = grad_logits.sum(0)
        grad_flat = grad_logits @ W2.T  # (N, HIDDEN)
        # pool grad
        grad_h_pool = grad_flat.reshape(N, C1, 4, 4)
        # unpool
        grad_h_reshaped = np.zeros_like(h_reshaped)
        for n in range(N):
            for c in range(C1):
                for i in range(4):
                    for j in range(4):
                        ih = pool_idx_h[n, c, i, j]
                        iw = pool_idx_w[n, c, i, j]
                        grad_h_reshaped[n, c, i, ih, j, iw] = grad_h_pool[n, c, i, j]
        grad_h = grad_h_reshaped.reshape(N, C1, 8, 8)
        # ReLU grad
        grad_conv = grad_h * relu_mask
        # conv grad
        grad_conv_flat = grad_conv.transpose(0, 2, 3, 1).reshape(N*8*8, C1)
        grad_W1 = col_flat.T @ grad_conv_flat  # (9, 8)
        grad_b1 = grad_conv_flat.sum(0)
        grad_col_flat = grad_conv_flat @ W1r.T  # (N*64, 9)
        # col2im not needed for input grad
        return [grad_W1.T.reshape(C1, 1, K1, K1), grad_b1, grad_W2, grad_b2]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            logits, cache = forward2(xb)
            # softmax + cross entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = probs / len(yb)
            grads = backward2(grad_logits, cache)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                gr += L2 * p
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights: magic, d, C1, K1, P1, POOL, CLASSES, then W1, b1, W2, b2 (all float32 little-endian)
    magic = 0x434E4E  # 'CNN'
    out = struct.pack("<7i", magic, d, C1, K1, P1, POOL, CLASSES)
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 28 || hd[0] != 0x434E4E) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C1 = hd[2], K1 = hd[3], P1 = hd[4], POOL = hd[5], CLASSES = hd[6];
    if (d != 64 || C1 != 8 || K1 != 3 || P1 != 1 || POOL != 2 || CLASSES != 10) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    const float *p = (const float *)(hd + 7);
    const float *W1 = p; p += C1 * 1 * K1 * K1;  // 8*1*3*3 = 72
    const float *b1 = p; p += C1;                // 8
    const float *W2 = p; p += 128 * CLASSES;     // 128*10 = 1280
    const float *b2 = p;                         // 10
    long expected = 28 + 4L*(72 + 8 + 1280 + 10);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * C1 * 8 * 8);
    float *relu_out = malloc(sizeof(float) * C1 * 8 * 8);
    float *pool_out = malloc(sizeof(float) * C1 * 4 * 4);
    float *fc_out = malloc(sizeof(float) * CLASSES);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Normalize input to float[1][8][8]
        float in[8][8];
        for (int y = 0; y < 8; y++)
            for (int x_ = 0; x_ < 8; x_++)
                in[y][x_] = xi[y*8 + x_] / 16.0f;

        // Conv1: 8 filters, 3x3, pad=1, stride=1
        for (int c = 0; c < C1; c++) {
            for (int y = 0; y < 8; y++) {
                for (int x_ = 0; x_ < 8; x_++) {
                    float sum = b1[c];
                    for (int ky = 0; ky < 3; ky++) {
                        int iy = y + ky - 1;
                        if (iy < 0 || iy >= 8) continue;
                        for (int kx = 0; kx < 3; kx++) {
                            int ix = x_ + kx - 1;
                            if (ix < 0 || ix >= 8) continue;
                            int w_idx = c * (3*3) + ky * 3 + kx;
                            sum += in[iy][ix] * W1[w_idx];
                        }
                    }
                    conv_out[c*64 + y*8 + x_] = sum;
                }
            }
        }

        // ReLU
        for (int j = 0; j < C1*64; j++)
            relu_out[j] = conv_out[j] > 0 ? conv_out[j] : 0;

        // MaxPool 2x2 stride 2
        for (int c = 0; c < C1; c++) {
            for (int py = 0; py < 4; py++) {
                for (int px = 0; px < 4; px++) {
                    float maxv = -1e30f;
                    for (int dy = 0; dy < 2; dy++) {
                        for (int dx = 0; dx < 2; dx++) {
                            float v = relu_out[c*64 + (py*2+dy)*8 + (px*2+dx)];
                            if (v > maxv) maxv = v;
                        }
                    }
                    pool_out[c*16 + py*4 + px] = maxv;
                }
            }
        }

        // FC: 128 -> 10
        for (int cl = 0; cl < CLASSES; cl++) {
            float sum = b2[cl];
            for (int h = 0; h < 128; h++)
                sum += pool_out[h] * W2[h*CLASSES + cl];
            fc_out[cl] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int cl = 1; cl < CLASSES; cl++)
            if (fc_out[cl] > fc_out[best]) best = cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```