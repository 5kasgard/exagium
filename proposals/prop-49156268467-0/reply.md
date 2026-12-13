```hypothesis
Family: label-tinycnn. A tiny CNN with 8 3x3 filters, ReLU, global average pooling, and a linear classifier. It exploits the 2D spatial structure of 8x8 digits, which linear models ignore. With ~170 parameters it should exceed label-linear's 0.961 accuracy while keeping inference cost low (similar to label-mlp16). If dev accuracy remains below 0.965 or instructions per item exceed 20000, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (fixed, no tuning)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
NUM_FILTERS = 8
FILTER_SIZE = 3  # 3x3
PADDING = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kh, kw, pad):
    """x: (B, C, H, W) -> (B*H*W, C*kh*kw)"""
    B, C, H, W = x.shape
    x_pad = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='constant')
    # Using stride tricks for efficient patch extraction
    from numpy.lib.stride_tricks import as_strided
    strides = x_pad.strides
    shape = (B, C, H, W, kh, kw)
    new_strides = (strides[0], strides[1], strides[2], strides[3], strides[2], strides[3])
    patches = as_strided(x_pad, shape=shape, strides=new_strides)
    return patches.reshape(B * H * W, C * kh * kw)

def col2im(col, x_shape, kh, kw, pad):
    """Inverse of im2col for gradient (not needed for input gradient here)."""
    pass  # We don't need input gradient.

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]  # 64
    n = X_bytes.shape[0]

    # Per-pixel normalization (ordinal)
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    # Build lookup table: for each pixel (0..63) and byte value (0..255) -> normalized float
    lookup = np.zeros((d, 256), dtype=np.float32)
    for j in range(d):
        lookup[j] = (np.arange(256, dtype=np.float32) - mean[j]) / std[j]

    # Normalize training data
    Z = (X - mean) / std  # (n, 64)
    # Reshape to (n, 1, 8, 8)
    Z = Z.reshape(n, 1, 8, 8)

    # Initialize weights
    rng = np.random.default_rng(SEED)
    fan_in_conv = FILTER_SIZE * FILTER_SIZE
    conv_w = (rng.normal(0, math.sqrt(2.0 / fan_in_conv), (NUM_FILTERS, fan_in_conv))).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, dtype=np.float32)
    fan_in_lin = NUM_FILTERS
    lin_w = (rng.normal(0, math.sqrt(2.0 / fan_in_lin), (C, NUM_FILTERS))).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Z[idx]  # (B, 1, 8, 8)
            yy = y[idx]
            B = x.shape[0]

            # Forward
            # im2col
            x_col = im2col(x, FILTER_SIZE, FILTER_SIZE, PADDING)  # (B*64, 9)
            # Conv: (B*64, 9) @ (9, NUM_FILTERS) -> (B*64, NUM_FILTERS)
            conv_out = x_col @ conv_w.T + conv_b  # (B*64, NUM_FILTERS)
            conv_out = conv_out.reshape(B, 8, 8, NUM_FILTERS).transpose(0, 3, 1, 2)  # (B, NUM_FILTERS, 8, 8)
            relu_out = np.maximum(conv_out, 0)
            # Global average pool
            pool = relu_out.mean(axis=(2, 3))  # (B, NUM_FILTERS)
            # Linear
            scores = pool @ lin_w.T + lin_b  # (B, C)
            # Softmax cross-entropy
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            d_scores = probs / B  # (B, C)

            # Backward
            # Linear
            d_lin_w = pool.T @ d_scores  # (NUM_FILTERS, C) -> transpose later
            d_lin_b = d_scores.sum(axis=0)
            d_pool = d_scores @ lin_w  # (B, NUM_FILTERS)

            # Pooling -> ReLU
            d_relu = d_pool[:, :, None, None] / 64.0  # (B, NUM_FILTERS, 1, 1)
            d_relu = np.broadcast_to(d_relu, relu_out.shape) * (conv_out > 0)  # (B, NUM_FILTERS, 8, 8)

            # Conv weights
            d_relu_flat = d_relu.transpose(0, 2, 3, 1).reshape(B * 64, NUM_FILTERS)  # (B*64, NUM_FILTERS)
            d_conv_w = x_col.T @ d_relu_flat  # (9, NUM_FILTERS) -> transpose to (NUM_FILTERS, 9)
            d_conv_b = d_relu_flat.sum(axis=0)

            # Gradients list matches params order
            grads = [d_conv_w.T, d_conv_b, d_lin_w.T, d_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                gr = gr.astype(np.float32)
                if i in (0, 2):  # weight matrices: add L2
                    gr += L2 * p
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    # Magic: 0x434E4E31 ('CNN1' little-endian)
    magic = 0x434E4E31
    header = struct.pack("<4i", magic, d, C, NUM_FILTERS)
    # We also need filter size? Hardcode to 3 in infer, but we can store for safety.
    # We'll store filter_size as well.
    header += struct.pack("<i", FILTER_SIZE)
    # Lookup table: d * 256 floats
    out_bytes = header + lookup.astype("<f4").tobytes()
    out_bytes += conv_w.astype("<f4").tobytes()
    out_bytes += conv_b.astype("<f4").tobytes()
    out_bytes += lin_w.astype("<f4").tobytes()
    out_bytes += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out_bytes)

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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], FS = hd[4];
    if (d != 64 || C != 10 || F != 8 || FS != 3) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    // Expected size: header(20) + lookup(d*256*4) + conv_w(F*9*4) + conv_b(F*4) + lin_w(C*F*4) + lin_b(C*4)
    long expected = 20 + (long)d * 256 * 4 + (long)F * 9 * 4 + (long)F * 4 + (long)C * F * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *lookup = (const float *)(wb + 20);
    const float *conv_w = (const float *)(wb + 20 + (long)d * 256 * 4);
    const float *conv_b = (const float *)(wb + 20 + (long)d * 256 * 4 + (long)F * 9 * 4);
    const float *lin_w = (const float *)(wb + 20 + (long)d * 256 * 4 + (long)F * 9 * 4 + (long)F * 4);
    const float *lin_b = (const float *)(wb + 20 + (long)d * 256 * 4 + (long)F * 9 * 4 + (long)F * 4 + (long)C * F * 4);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // Pre-load conv weights into local array for speed: [F][3][3]
    float cv[8][3][3];
    for (int f = 0; f < F; f++) {
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                cv[f][i][j] = conv_w[f * 9 + i * 3 + j];
            }
        }
    }
    float cb[8];
    memcpy(cb, conv_b, 8 * sizeof(float));
    // Linear weights: [C][F]
    float lw[10][8];
    for (int c = 0; c < C; c++) {
        for (int f = 0; f < F; f++) {
            lw[c][f] = lin_w[c * F + f];
        }
    }
    float lb[10];
    memcpy(lb, lin_b, 10 * sizeof(float));

    float in_arr[8][8];
    float filter_sum[8];
    float scores[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Convert bytes to normalized floats using lookup
        for (int j = 0; j < d; j++) {
            in_arr[j / 8][j % 8] = lookup[j * 256 + xi[j]];
        }
        // Convolution + ReLU + global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int r = 0; r < 8; r++) {
                for (int c = 0; c < 8; c++) {
                    float val = cb[f];
                    for (int di = 0; di < 3; di++) {
                        int rr = r + di - 1;
                        if (rr < 0 || rr >= 8) continue;
                        for (int dj = 0; dj < 3; dj++) {
                            int cc = c + dj - 1;
                            if (cc < 0 || cc >= 8) continue;
                            val += in_arr[rr][cc] * cv[f][di][dj];
                        }
                    }
                    if (val > 0.0f) sum += val;
                }
            }
            filter_sum[f] = sum / 64.0f;
        }
        // Linear layer
        for (int c = 0; c < C; c++) {
            float s = lb[c];
            for (int f = 0; f < F; f++) {
                s += filter_sum[f] * lw[c][f];
            }
            scores[c] = s;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```