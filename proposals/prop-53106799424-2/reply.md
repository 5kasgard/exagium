```hypothesis
We propose a small 1D CNN with global max pooling (family "anomcnn"). The input is a 64-sample quantized time series; anomalies are local (spikes) or global (level shift, frequency change). A convolutional layer with a few filters can detect these patterns, and global max pooling aggregates the most salient responses. This should outperform the linear per-byte model (label-linear) because it captures local temporal structure, while remaining very fast (few thousand instructions per item). If the dev accuracy does not exceed 0.97, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then train on all)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
F = 16          # number of filters
K = 5           # kernel size
PAD = K // 2    # padding for 'same' output
POOL = 0        # 0 = max pooling

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kernel_size, stride=1, padding=0):
    """x: (N, C, L) -> col: (N*out_L, C*kernel_size), out_L"""
    N, C, L = x.shape
    out_L = (L + 2*padding - kernel_size) // stride + 1
    x_padded = np.pad(x, ((0,0),(0,0),(padding,padding)), mode='constant')
    col = np.zeros((N, C, kernel_size, out_L), dtype=x.dtype)
    for i in range(out_L):
        col[:, :, :, i] = x_padded[:, :, i*stride:i*stride+kernel_size]
    col = col.transpose(0, 3, 1, 2).reshape(N * out_L, C * kernel_size)
    return col, out_L

def col2im(dcol, N, C, L, kernel_size, stride, padding, out_L):
    """dcol: (N*out_L, C*kernel_size) -> dx: (N, C, L)"""
    dx_padded = np.zeros((N, C, L + 2*padding), dtype=dcol.dtype)
    dcol_reshaped = dcol.reshape(N, out_L, C, kernel_size).transpose(0, 2, 3, 1)
    for i in range(out_L):
        dx_padded[:, :, i*stride:i*stride+kernel_size] += dcol_reshaped[:, :, :, i]
    if padding > 0:
        dx = dx_padded[:, :, padding:-padding]
    else:
        dx = dx_padded
    return dx

def softmax_cross_entropy_grad(logits, y):
    """logits: (N, C), y: (N,) -> dlogits: (N, C)"""
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64

    # Normalize bytes to [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5
    X = X[:, None, :]  # (N, 1, 64)

    rng = np.random.default_rng(SEED)

    # Initialize weights
    # conv_weight: (F, 1*K)
    scale = math.sqrt(6.0 / (1 * K))
    conv_w = (rng.uniform(-1, 1, (F, 1 * K)) * scale).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # linear_weight: (C, F)
    scale2 = math.sqrt(6.0 / F)
    lin_w = (rng.uniform(-1, 1, (C, F)) * scale2).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]          # (B, 1, 64)
            yy = y[idx]         # (B,)
            B = x.shape[0]

            # Forward
            col, out_L = im2col(x, K, padding=PAD)          # (B*64, 1*K)
            conv_out = col @ conv_w.T + conv_b                # (B*64, F)
            h = conv_out.reshape(B, out_L, F).transpose(0, 2, 1)  # (B, F, 64)
            h_relu = np.maximum(h, 0)
            pool = h_relu.max(axis=2)                       # (B, F)
            logits = pool @ lin_w.T + lin_b                   # (B, C)

            # Loss gradient
            dlogits = softmax_cross_entropy_grad(logits, yy)  # (B, C)

            # Backward linear
            dlin_w = dlogits.T @ pool + L2 * lin_w
            dlin_b = dlogits.sum(axis=0)
            dpool = dlogits @ lin_w                           # (B, F)

            # Backward max pooling
            max_vals = pool[:, :, None]                       # (B, F, 1)
            mask = (h_relu == max_vals)                       # (B, F, 64)
            counts = mask.sum(axis=2, keepdims=True)          # (B, F, 1)
            dpool_expanded = np.where(max_vals > 0, mask * dpool[:, :, None] / counts, 0)

            # Backward ReLU
            dh = dpool_expanded * (h > 0)                     # (B, F, 64)

            # Backward convolution
            dh_flat = dh.transpose(0, 2, 1).reshape(B * out_L, F)  # (B*64, F)
            dconv_w = dh_flat.T @ col + L2 * conv_w
            dconv_b = dh_flat.sum(axis=0)
            dcol = dh_flat @ conv_w                           # (B*64, 1*K)
            dx = col2im(dcol, B, 1, 64, K, 1, PAD, out_L)     # (B, 1, 64)

            grads = [dconv_w, dconv_b, dlin_w, dlin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x434E4E31  # 'CNN1' little-endian
    header = struct.pack("<6i", magic, d, F, K, POOL, C)
    # conv_w: (F, K) -> float32
    # conv_b: (F,)
    # lin_w: (C, F)
    # lin_b: (C,)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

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
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], pool_type = hd[4], C = hd[5];
    if (d != 64 || F != 16 || K != 5 || pool_type != 0 || C != 2) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    long expected = 24 + (long)F*K*4 + (long)F*4 + (long)C*F*4 + (long)C*4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_w = (const float *)(hd + 6);
    const float *conv_b = conv_w + (long)F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float conv_out[16][64];
    float h_relu[16][64];
    float pool[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input to [-1,1]
        float in[64];
        for (int j = 0; j < d; j++) in[j] = (xi[j] - 127.5f) / 127.5f;

        // Convolution (1 input channel, F filters, kernel K, padding PAD)
        int PAD = K / 2;
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - PAD + kk;
                    if (idx >= 0 && idx < d) {
                        sum += in[idx] * conv_w[f * K + kk];
                    }
                }
                conv_out[f][t] = sum;
                h_relu[f][t] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = h_relu[f][0];
            for (int t = 1; t < d; t++) if (h_relu[f][t] > maxv) maxv = h_relu[f][t];
            pool[f] = maxv;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * lin_w[c * F + f];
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