```hypothesis
Family: label-conv1d. A 1D convolutional network with 8 filters of kernel size 5, ReLU, global max pooling, and a 2-class linear head. Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; weight-sharing convolutions detect them translation-invariantly, while label-linear treats each time step independently. The model has ~66 parameters (vs 32K for label-linear), so inference is far cheaper. If dev accuracy does not exceed label-linear by ≥1%, the approach fails.
```

```python
import json
import math
import struct
import sys

import numpy as np

# Hyperparameters
SEED = 1
FILTERS = 8
KERNEL_SIZE = 5
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8

MAGIC = 0x434F4E31  # 'CON1' in little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 64

    # Convert bytes to float: inverse of (x+4)/8*255
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0  # shape (n, 64)

    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Initialize weights
    scale_conv = math.sqrt(2.0 / KERNEL_SIZE)
    W_conv = (rng.normal(0, scale_conv, (FILTERS, KERNEL_SIZE))).astype(np.float32)
    b_conv = np.zeros(FILTERS, dtype=np.float32)

    scale_dense = math.sqrt(2.0 / FILTERS)
    W_dense = (rng.normal(0, scale_dense, (FILTERS, C))).astype(np.float32)
    b_dense = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    from numpy.lib.stride_tricks import sliding_window_view

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            B = len(idx)

            # Forward
            patches = sliding_window_view(x_batch, window_shape=KERNEL_SIZE, axis=1)  # (B, 60, 5)
            conv_out = np.matmul(patches, W_conv.T) + b_conv  # (B, 60, FILTERS)
            relu_out = np.maximum(conv_out, 0)
            max_vals = np.max(relu_out, axis=1)  # (B, FILTERS)
            max_mask = (relu_out == max_vals[:, None, :])  # (B, 60, FILTERS)
            logits = np.matmul(max_vals, W_dense) + b_dense  # (B, C)

            # Softmax cross-entropy gradient
            logits_max = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            dlogits = probs
            dlogits[np.arange(B), y_batch] -= 1.0
            dlogits /= B

            # Dense gradients
            dW_dense = np.matmul(max_vals.T, dlogits)
            db_dense = np.sum(dlogits, axis=0)

            # Backprop through max pooling
            dmax_vals = np.matmul(dlogits, W_dense.T)  # (B, FILTERS)
            drelu_out = np.zeros_like(relu_out)
            for f in range(FILTERS):
                mask_f = max_mask[:, :, f]
                counts = mask_f.sum(axis=1)
                counts[counts == 0] = 1
                drelu_out[:, :, f] = mask_f * (dmax_vals[:, f] / counts)[:, None]

            # Backprop through ReLU
            dconv_out = drelu_out * (conv_out > 0)

            # Conv gradients
            patches_flat = patches.reshape(-1, KERNEL_SIZE)
            dconv_out_flat = dconv_out.reshape(-1, FILTERS)
            dW_conv = np.matmul(dconv_out_flat.T, patches_flat)
            db_conv = np.sum(dconv_out_flat, axis=0)

            # L2 regularization
            dW_conv += L2 * W_conv
            dW_dense += L2 * W_dense

            grads = [dW_conv, db_conv, dW_dense, db_dense]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Write weights
    out_bytes = struct.pack("<iiiii", MAGIC, d, FILTERS, KERNEL_SIZE, C)
    out_bytes += W_conv.astype("<f4").tobytes()
    out_bytes += b_conv.astype("<f4").tobytes()
    out_bytes += W_dense.astype("<f4").tobytes()
    out_bytes += b_dense.astype("<f4").tobytes()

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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1];
    int FILTERS = hd[2];
    int KERNEL_SIZE = hd[3];
    int C = hd[4];
    if (d != 64 || C != 2) { fprintf(stderr, "bad weights dimensions\n"); return 3; }
    int num_floats = FILTERS * KERNEL_SIZE + FILTERS + FILTERS * C + C;
    if (nw != 20 + num_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *floats = (float *)(wbuf + 20);
    float *W_conv = floats;
    float *b_conv = W_conv + FILTERS * KERNEL_SIZE;
    float *W_dense = b_conv + FILTERS;
    float *b_dense = W_dense + FILTERS * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *max_vals = malloc(FILTERS * sizeof(float));
    if (!max_vals) { fprintf(stderr, "malloc failed\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Convert bytes to float: (byte/255.0)*8.0 - 4.0
        float input[64];
        for (int j = 0; j < d; j++) {
            input[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }

        // Convolution + ReLU + max pooling
        for (int f = 0; f < FILTERS; f++) {
            max_vals[f] = -1e30f;
        }

        int out_len = d - KERNEL_SIZE + 1;
        for (int t = 0; t < out_len; t++) {
            for (int f = 0; f < FILTERS; f++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < KERNEL_SIZE; kk++) {
                    sum += input[t + kk] * W_conv[f * KERNEL_SIZE + kk];
                }
                if (sum < 0) sum = 0;
                if (sum > max_vals[f]) max_vals[f] = sum;
            }
        }

        // Dense layer
        float scores[2];
        for (int c = 0; c < C; c++) {
            scores[c] = b_dense[c];
            for (int f = 0; f < FILTERS; f++) {
                scores[c] += max_vals[f] * W_dense[f * C + c];
            }
        }

        // Argmax
        unsigned char best = 0;
        if (scores[1] > scores[0]) best = 1;

        put_rec(stdout, &best, 1);
    }

    free(max_vals);
    return 0;
}
```