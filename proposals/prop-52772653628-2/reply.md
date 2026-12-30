```hypothesis
Family: label-tinycnn. A 1D CNN with 8 filters (kernel 5), global average pooling, and a dense layer.
Why: Anomalies (spike, level shift, frequency change) create local temporal patterns that convolutions capture better than per-position linear models.
Failure mode: If accuracy does not beat label-linear, the quantized byte representation may destroy the local structure needed for convolutional features.
```

```python
"""label-tinycnn: tiny 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input 64 -> per-position standardization -> conv1d(8 filters, kernel=5, pad=2) -> ReLU
-> global average pooling -> dense(2) -> logits. Adam lr=3e-3, L2=1e-4, batch=64, max 600k samples.
Weights format: magic 0x54434E31, int32 d=64, k=5, oc=8, C=2; float32 mean[64], std[64],
conv_w[8*5], conv_b[8], dense_w[2*8], dense_b[2]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

# Architecture
KERNEL = 5
OUT_CH = 8
PAD = 2  # (KERNEL-1)//2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kernel, pad):
    """x: (B, L) -> (B*L, kernel) with zero padding."""
    B, L = x.shape
    x_pad = np.pad(x, ((0,0),(pad,pad)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(x_pad, kernel, axis=1)  # (B, L, kernel)
    return cols.reshape(B * L, kernel)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    C = card["classes"]
    assert C == 2

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Per-position standardization
    X_float = X_bytes.astype(np.float32)
    mean = X_float.mean(axis=0)
    std = X_float.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X_float - mean) / std  # (n, 64)

    # Initialize parameters
    rng = np.random.default_rng(SEED)
    # conv weight: (OUT_CH, KERNEL)
    conv_w = (rng.normal(0, math.sqrt(2.0 / KERNEL), (OUT_CH, KERNEL))).astype(np.float32)
    conv_b = np.zeros(OUT_CH, np.float32)
    # dense weight: (C, OUT_CH)
    dense_w = (rng.normal(0, math.sqrt(2.0 / OUT_CH), (C, OUT_CH))).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute number of epochs
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    idx_all = np.arange(n)

    for epoch in range(epochs):
        order = rng.permutation(idx_all)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_norm[idx]           # (B, 64)
            yy = y[idx]               # (B,)
            B = x.shape[0]

            # Forward
            # im2col: (B*64, 5)
            col = im2col(x, KERNEL, PAD)
            # conv: (B*64, 8)
            conv_out = col @ conv_w.T + conv_b  # (B*64, OUT_CH)
            relu_out = np.maximum(conv_out, 0)
            # reshape to (B, 64, OUT_CH)
            relu_out = relu_out.reshape(B, 64, OUT_CH)
            # global average pooling: (B, OUT_CH)
            gap = relu_out.mean(axis=1)
            # dense: (B, C)
            logits = gap @ dense_w.T + dense_b

            # Softmax + cross-entropy gradient
            max_logit = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logit)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, C)

            # Backward dense
            grad_dense_w = grad_logits.T @ gap + L2 * dense_w  # (C, OUT_CH)
            grad_dense_b = grad_logits.sum(axis=0)             # (C,)
            grad_gap = grad_logits @ dense_w                   # (B, OUT_CH)

            # Backward global average pooling
            grad_relu = grad_gap[:, None, :] / 64.0            # (B, 1, OUT_CH) -> broadcast to (B, 64, OUT_CH)
            grad_relu = np.broadcast_to(grad_relu, (B, 64, OUT_CH))

            # Backward ReLU
            grad_conv = grad_relu * (conv_out.reshape(B, 64, OUT_CH) > 0)

            # Backward conv (using im2col)
            grad_conv_flat = grad_conv.reshape(B * 64, OUT_CH)  # (B*64, OUT_CH)
            grad_conv_w = grad_conv_flat.T @ col + L2 * conv_w  # (OUT_CH, KERNEL)
            grad_conv_b = grad_conv_flat.sum(axis=0)            # (OUT_CH,)

            grads = [grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x54434E31  # 'TCN1'
    header = struct.pack("<5i", magic, d, KERNEL, OUT_CH, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        dense_w.astype("<f4").tobytes() +
        dense_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1).
 * Weights format: magic 0x54434E31, int32 d=64, k=5, oc=8, C=2;
 * float32 mean[64], std[64], conv_w[8*5], conv_b[8], dense_w[2*8], dense_b[2]. */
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
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], OC = hd[3], C = hd[4];
    if (d != 64 || K != 5 || OC != 8 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }

    // Expected weight size: header 20 bytes + mean[64]*4 + std[64]*4 + conv_w[40]*4 + conv_b[8]*4 + dense_w[16]*4 + dense_b[2]*4
    long expected = 20 + (64+64+40+8+16+2)*4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(hd + 5);
    float *mean = ptr; ptr += 64;
    float *std  = ptr; ptr += 64;
    float *conv_w = ptr; ptr += 40;   // 8*5
    float *conv_b = ptr; ptr += 8;
    float *dense_w = ptr; ptr += 16;  // 2*8
    float *dense_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float in_norm[64];
    float conv_out[64][8];   // after ReLU
    float gap[8];
    float logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input
        for (int j = 0; j < d; j++) {
            float val = xi[j];
            in_norm[j] = (val - mean[j]) / std[j];
        }

        // Convolution + ReLU (with zero padding)
        for (int c = 0; c < OC; c++) {
            conv_b[c] = conv_b[c]; // silence unused warning if any
        }
        for (int t = 0; t < d; t++) {
            for (int c = 0; c < OC; c++) {
                float sum = conv_b[c];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - 2 + kk; // PAD = 2
                    float w = conv_w[c * K + kk];
                    if (idx >= 0 && idx < d) {
                        sum += in_norm[idx] * w;
                    }
                }
                conv_out[t][c] = sum > 0 ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int c = 0; c < OC; c++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[t][c];
            gap[c] = sum / d;
        }

        // Dense layer
        for (int cl = 0; cl < C; cl++) {
            float sum = dense_b[cl];
            for (int c = 0; c < OC; c++) {
                sum += gap[c] * dense_w[cl * OC + c];
            }
            logits[cl] = sum;
        }

        // Argmax
        out_byte = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```