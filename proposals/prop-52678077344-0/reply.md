```hypothesis
Family: label-cnn1d. A 1D CNN (8 filters, kernel 3) with global average pooling and a dense layer captures local temporal patterns (spikes, level shifts, frequency changes) better than a linear model. The model adds ~1.6k multiply-adds per item (vs. 128 for linear) but should raise dev accuracy by >1%. If dev accuracy does not beat label-linear by at least 1%, the extra cost is not justified.
```

```python
"""label-cnn1d: 1D convolutional network for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-scoring -> Conv1D(F=8, K=3, padding=same) -> ReLU -> GlobalAvgPool -> Dense(2).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic (seed=1)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
F = 8          # number of filters
K = 3          # kernel size
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Per-position mean/std on full training set
    X_f64 = X.astype(np.float64)
    mean = X_f64.mean(axis=0)
    std = X_f64.std(axis=0)
    std[std == 0] = 1.0
    X_norm = ((X_f64 - mean) / std).astype(np.float32)  # (n, d)

    # Initialize parameters
    # Conv: (F, K)
    conv_W = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # Dense: (F, C)
    dense_W = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, dense_W, dense_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    pad = K // 2

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]           # (B, d)
            yy = y[idx]               # (B,)
            B = x.shape[0]

            # Forward
            # Pad
            x_pad = np.pad(x, ((0,0),(pad,pad)), mode='constant')  # (B, d+2)
            # Conv: (B, d, F)
            conv_out = np.zeros((B, d, F), np.float32)
            for f in range(F):
                w = conv_W[f]
                for i in range(d):
                    conv_out[:, i, f] = np.dot(x_pad[:, i:i+K], w)
            conv_out += conv_b
            relu_out = np.maximum(conv_out, 0)
            pool = relu_out.mean(axis=1)                 # (B, F)
            logits = pool @ dense_W + dense_b            # (B, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = probs / B                          # (B, C)

            # Backward dense
            d_dense_W = pool.T @ dlogits + L2 * dense_W   # (F, C)
            d_dense_b = dlogits.sum(axis=0)               # (C,)
            d_pool = dlogits @ dense_W.T                  # (B, F)

            # Backward pool (global avg)
            d_relu = d_pool[:, np.newaxis, :] / d         # (B, 1, F) -> broadcast to (B, d, F)

            # Backward ReLU
            d_conv = d_relu * (conv_out > 0)              # (B, d, F)

            # Backward conv
            d_conv_W = np.zeros_like(conv_W)
            d_conv_b = d_conv.sum(axis=(0,1))             # (F,)
            for f in range(F):
                for i in range(d):
                    # x_pad[:, i:i+K] shape (B, K), d_conv[:, i, f] shape (B,)
                    d_conv_W[f] += np.dot(x_pad[:, i:i+K].T, d_conv[:, i, f])
            d_conv_W += L2 * conv_W

            # Input gradient not needed

            grads = [d_conv_W, d_conv_b, d_dense_W, d_dense_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] *= 0.9; m[i] += 0.1 * gr
                v[i] *= 0.999; v[i] += 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Header: magic, d, in_ch, F, K, C
    magic = 0x434E4E31  # 'CNN1' little-endian
    hdr = struct.pack("<6i", magic, d, 1, F, K, C)
    # mean, std (float32)
    mean32 = mean.astype(np.float32)
    std32 = std.astype(np.float32)
    # Parameters
    conv_W32 = conv_W.astype(np.float32)
    conv_b32 = conv_b.astype(np.float32)
    dense_W32 = dense_W.astype(np.float32)
    dense_b32 = dense_b.astype(np.float32)

    out = (hdr +
           mean32.tobytes() +
           std32.tobytes() +
           conv_W32.tobytes() +
           conv_b32.tobytes() +
           dense_W32.tobytes() +
           dense_b32.tobytes())
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], in_ch = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || in_ch != 1 || C != 2 || F <= 0 || K != 3) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    size_t expected = 24
        + (size_t)d * 4 * 2          // mean, std
        + (size_t)F * K * 4          // conv_W
        + (size_t)F * 4              // conv_b
        + (size_t)F * C * 4          // dense_W
        + (size_t)C * 4;             // dense_b
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 6);
    const float *std  = mean + d;
    const float *conv_W = std + d;
    const float *conv_b = conv_W + F * K;
    const float *dense_W = conv_b + F;
    const float *dense_b = dense_W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution with zero padding (same)
        for (int f = 0; f < F; f++) {
            const float *w = conv_W + f * K;
            for (int j = 0; j < d; j++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    float val = (idx >= 0 && idx < d) ? x_norm[idx] : 0.0f;
                    sum += val * w[kk];
                }
                conv_out[j * F + f] = sum;
            }
        }

        // ReLU + global average pooling
        for (int f = 0; f < F; f++) pool[f] = 0.0f;
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < F; f++) {
                float v = conv_out[j * F + f];
                if (v > 0) pool[f] += v;
            }
        }
        for (int f = 0; f < F; f++) pool[f] /= d;

        // Dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * dense_W[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```