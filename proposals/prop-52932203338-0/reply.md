```hypothesis
We propose a tiny 1D CNN family "anomnet" that normalizes each of the 64 time-step positions, applies a single convolutional layer (8 filters, kernel 3, padding=1), ReLU, global max pooling, and a 2-class linear head. This captures local anomaly signatures (spikes, level shifts, frequency changes) with far fewer parameters than the linear lookup-table baseline. It should exceed label-linear's 0.9695 dev accuracy while keeping inference under ~3k instructions/item. If dev accuracy falls below 0.97, the architecture is insufficient for this task.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
NUM_FILTERS = 8
KERNEL_SIZE = 3
PADDING = 1  # same padding for length 64

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    train_in = sys.argv[2]
    train_key = sys.argv[3]
    weights_path = sys.argv[4]

    # Load data
    X_bytes = np.frombuffer(b"".join(records(train_in)), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(train_key)], dtype=np.int64)
    n = X_bytes.shape[0]

    # Per-position normalization (float32)
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std

    rng = np.random.default_rng(SEED)

    # Initialize weights
    # Conv: (F, K)
    scale_conv = math.sqrt(2.0 / KERNEL_SIZE)
    Wc = (rng.normal(0, scale_conv, (NUM_FILTERS, KERNEL_SIZE))).astype(np.float32)
    bc = np.zeros(NUM_FILTERS, np.float32)
    # Dense: (F, C)
    scale_dense = math.sqrt(1.0 / NUM_FILTERS)
    Wd = (rng.normal(0, scale_dense, (NUM_FILTERS, C))).astype(np.float32)
    bd = np.zeros(C, np.float32)

    params = [Wc, bc, Wd, bd]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Training loop
    epochs = min(MAX_EPOCHS, math.ceil(600000 / n))
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]          # (B, 64)
            yy = y[idx]              # (B,)
            B = x.shape[0]

            # ---- Forward ----
            # Pad x: (B, 66) with zeros on both sides
            x_pad = np.pad(x, ((0,0), (PADDING, PADDING)), mode='constant')  # (B, 66)
            # Conv: (B, 64, F)
            z_conv = np.zeros((B, d, NUM_FILTERS), np.float32)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    z_conv[:, :, f] += x_pad[:, k:k+d] * Wc[f, k]
                z_conv[:, :, f] += bc[f]
            # ReLU
            h = np.maximum(z_conv, 0)
            # Global max pooling
            pool = h.max(axis=1)                 # (B, F)
            # Argmax indices for backprop
            argmax = h.argmax(axis=1)            # (B, F)
            # Dense
            logits = pool @ Wd + bd              # (B, C)
            # Softmax cross-entropy
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Loss gradient
            grad_logits = probs
            grad_logits[np.arange(B), yy] -= 1.0
            grad_logits /= B

            # ---- Backward ----
            # Dense
            grad_Wd = pool.T @ grad_logits + L2 * Wd
            grad_bd = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ Wd.T       # (B, F)

            # Pooling (max)
            grad_h = np.zeros_like(h)
            for f in range(NUM_FILTERS):
                grad_h[np.arange(B), argmax[:, f], f] = grad_pool[:, f]

            # ReLU
            grad_z_conv = grad_h * (z_conv > 0)

            # Conv
            grad_Wc = np.zeros_like(Wc)
            grad_bc = np.zeros_like(bc)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    grad_Wc[f, k] = np.sum(grad_z_conv[:, :, f] * x_pad[:, k:k+d]) + L2 * Wc[f, k]
                grad_bc[f] = grad_z_conv[:, :, f].sum()

            grads = [grad_Wc, grad_bc, grad_Wd, grad_bd]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ---- Save weights ----
    # Magic: 0x414E4D4C ("ANML" little-endian)
    magic = 0x414E4D4C
    header = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    # Floats: mean[64], std[64], Wc[F*K], bc[F], Wd[F*C], bd[C]
    float_arrays = [mean, std, Wc.ravel(), bc, Wd.ravel(), bd]
    float_bytes = b"".join(arr.astype("<f4").tobytes() for arr in float_arrays)
    with open(weights_path, "wb") as f:
        f.write(header + float_bytes)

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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x414E4D4C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    /* Expected float count: mean[64] + std[64] + Wc[24] + bc[8] + Wd[16] + bd[2] = 178 */
    long expected = 20 + 178L * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += 64;
    const float *std  = ptr; ptr += 64;
    const float *Wc   = ptr; ptr += 24;   // [F][K]
    const float *bc   = ptr; ptr += 8;
    const float *Wd   = ptr; ptr += 16;   // [F][C]
    const float *bd   = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float x_norm[64];
    float x_pad[66];
    float conv_out[64][8];
    float pool_max[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }
        // Pad with zeros
        x_pad[0] = 0.0f;
        memcpy(x_pad + 1, x_norm, 64 * sizeof(float));
        x_pad[65] = 0.0f;

        // Convolution + ReLU
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float sum = bc[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += x_pad[t + kk] * Wc[f * K + kk];
                }
                conv_out[t][f] = sum > 0.0f ? sum : 0.0f;
            }
        }
        // Global max pooling
        for (int f = 0; f < F; f++) {
            float m = conv_out[0][f];
            for (int t = 1; t < d; t++) if (conv_out[t][f] > m) m = conv_out[t][f];
            pool_max[f] = m;
        }
        // Dense
        for (int c = 0; c < C; c++) {
            float sum = bd[c];
            for (int f = 0; f < F; f++) {
                sum += pool_max[f] * Wd[f * C + c];
            }
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```