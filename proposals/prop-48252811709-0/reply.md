```hypothesis
A tiny CNN with one 3x3 convolutional filter (36 ReLU features) followed by a linear layer captures the 2D spatial structure of 8x8 digits better than a flat linear model, while keeping parameter count (~380) and inference cost similar. If dev accuracy does not exceed label-linear (0.9613) or instructions per item are higher, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed architecture hyperparameters
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
FILTER_SIZE = 3
OUT_CHANNELS = 1
HEIGHT = 8
WIDTH = 8
CLASSES = 10

rng = np.random.default_rng(SEED)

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
    n, d = X.shape
    assert d == HEIGHT * WIDTH
    C = card["classes"]
    assert C == CLASSES

    # Per-pixel normalization
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = ((Xf - mean) / std).astype(np.float32)   # (n, 64)

    # Initialize weights
    fan_in_conv = FILTER_SIZE * FILTER_SIZE
    fan_out_conv = (HEIGHT - FILTER_SIZE + 1) * (WIDTH - FILTER_SIZE + 1) * OUT_CHANNELS  # 36
    conv_w = rng.normal(0, math.sqrt(2.0 / fan_in_conv), size=(fan_in_conv,)).astype(np.float32)
    conv_b = np.zeros(OUT_CHANNELS, dtype=np.float32)
    fc_in = fan_out_conv
    fc_w = rng.normal(0, math.sqrt(6.0 / (fc_in + C)), size=(C, fc_in)).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    param_shapes = [p.shape for p in params]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute im2col indices for fast convolution
    # Using sliding_window_view (numpy >= 1.20)
    from numpy.lib.stride_tricks import sliding_window_view
    def conv_forward(x):  # x: (batch, 64)
        x_img = x.reshape(-1, HEIGHT, WIDTH)                     # (batch, 8, 8)
        patches = sliding_window_view(x_img, (FILTER_SIZE, FILTER_SIZE), axis=(1,2))  # (batch, 6, 6, 3, 3)
        patches = patches.reshape(-1, fan_out_conv, fan_in_conv) # (batch, 36, 9)
        out = patches @ conv_w + conv_b                          # (batch, 36)
        return np.maximum(out, 0, out=out)                       # ReLU in-place

    def forward(x):
        h = conv_forward(x)                                      # (batch, 36)
        logits = h @ fc_w.T + fc_b                               # (batch, 10)
        return logits, h

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, h = forward(xb)
            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = (probs / len(yb)).astype(np.float32)   # (batch, 10)

            # FC gradients
            grad_fc_w = grad_logits.T @ h + L2 * fc_w            # (10, 36)
            grad_fc_b = grad_logits.sum(axis=0)                  # (10,)
            grad_h = grad_logits @ fc_w                          # (batch, 36)

            # Conv gradients (through ReLU)
            grad_h_pre = grad_h * (h > 0)                        # (batch, 36)
            # Need patches again for conv_w gradient
            xb_img = xb.reshape(-1, HEIGHT, WIDTH)
            patches = sliding_window_view(xb_img, (FILTER_SIZE, FILTER_SIZE), axis=(1,2))
            patches = patches.reshape(-1, fan_out_conv, fan_in_conv)  # (batch, 36, 9)
            # grad_conv_w = sum over batch and spatial of patches * grad_h_pre
            # patches: (batch, 36, 9), grad_h_pre: (batch, 36) -> want (9,)
            grad_conv_w = np.einsum('bij,bi->j', patches, grad_h_pre).astype(np.float32) + L2 * conv_w
            grad_conv_b = grad_h_pre.sum(axis=0).astype(np.float32)   # (1,) but keep shape

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights: magic, d, C, H, W, filter_size, out_channels, then floats
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<7i", magic, d, C, HEIGHT, WIDTH, FILTER_SIZE, OUT_CHANNELS)
    # floats order: mean[64], std[64], conv_w[9], conv_b[1], fc_w[10*36], fc_b[10]
    flat = np.concatenate([
        mean.astype(np.float32),
        std.astype(np.float32),
        conv_w,
        conv_b,
        fc_w.ravel(order='C'),   # row-major: class 0 weights, class 1, ...
        fc_b
    ])
    out = header + flat.tobytes()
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
    if (nw < 28 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], H = hd[3], W = hd[4], FS = hd[5], OC = hd[6];
    if (d != 64 || C != 10 || H != 8 || W != 8 || FS != 3 || OC != 1) {
        fprintf(stderr, "unexpected architecture parameters\n"); return 3;
    }
    int OH = H - FS + 1;  // 6
    int OW = W - FS + 1;  // 6
    int FC_IN = OH * OW * OC;  // 36
    long expected_floats = (long)d + d + FS*FS*OC + OC + (long)FC_IN * C + C;
    long expected_bytes = 28 + expected_floats * 4;
    if (nw != expected_bytes) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected_bytes); return 3; }

    const float *fptr = (const float *)(hd + 7);
    const float *mean = fptr; fptr += d;
    const float *std  = fptr; fptr += d;
    const float *conv_w = fptr; fptr += FS*FS*OC;
    const float *conv_b = fptr; fptr += OC;
    const float *fc_w = fptr; fptr += (long)FC_IN * C;
    const float *fc_b = fptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * FC_IN);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        float xn[64];
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // Convolution + ReLU
        for (int oy = 0; oy < OH; oy++) {
            for (int ox = 0; ox < OW; ox++) {
                float sum = conv_b[0];
                for (int fy = 0; fy < FS; fy++) {
                    for (int fx = 0; fx < FS; fx++) {
                        int iy = oy + fy;
                        int ix = ox + fx;
                        int idx = iy * W + ix;
                        sum += xn[idx] * conv_w[fy * FS + fx];
                    }
                }
                conv_out[oy * OW + ox] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Fully connected
        for (int c = 0; c < C; c++) {
            float s = fc_b[c];
            const float *w = fc_w + (long)c * FC_IN;
            for (int k = 0; k < FC_IN; k++) s += conv_out[k] * w[k];
            scores[c] = s;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```