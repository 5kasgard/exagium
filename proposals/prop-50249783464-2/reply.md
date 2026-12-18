```hypothesis
Family: label-conv1d (1D convolutional network with byte-wise lookup tables).
Why: The anomaly task involves 1D time-series windows where anomalies (spikes, level shifts, frequency changes) manifest as local patterns. A small 1D convolution (kernel=3, 16 filters) with ReLU and global average pooling captures such patterns efficiently. Using lookup tables for the first layer (mapping each byte value to a filter response) keeps inference fast and deterministic.
Failure: If dev accuracy does not exceed label-linear, or if inference instructions per item increase by more than ~20%.
```
```python
"""label-conv1d: 1D convolutional network with byte-wise lookup tables for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: 16 filters, kernel size 3, ReLU, global average pooling, linear output (2 classes).
Weights format: magic 0x434F4E56, d, num_filters, kernel_size, num_classes;
float32 conv_tables[num_filters][kernel_size][256], out_weights[num_filters][num_classes], out_bias[num_classes]."""
import json, math, struct, sys

import numpy as np

NUM_FILTERS = 16
KERNEL_SIZE = 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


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
    C = card["classes"]
    assert d == 64 and C == 2 and KERNEL_SIZE == 3

    rng = np.random.default_rng(SEED)
    # Initialize parameters
    conv_tables = (rng.normal(0, 0.01, (NUM_FILTERS, KERNEL_SIZE, 256))).astype(np.float32)
    out_weights = (rng.normal(0, 0.01, (NUM_FILTERS, C))).astype(np.float32)
    out_bias = np.zeros(C, dtype=np.float32)

    params = [conv_tables, out_weights, out_bias]
    # Adam state: m, v for each param
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    num_pos = d - KERNEL_SIZE + 1  # 62
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 64)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward pass
            # conv_out: (B, NUM_FILTERS, num_pos)
            conv_out = np.zeros((B, NUM_FILTERS, num_pos), dtype=np.float32)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    # table: (256,), indices: xb[:, k:k+num_pos] -> (B, num_pos)
                    conv_out[:, f, :] += conv_tables[f, k, xb[:, k:k + num_pos]]

            # ReLU
            relu_out = np.maximum(conv_out, 0.0)
            # Global average pooling
            pooled = relu_out.mean(axis=2)  # (B, NUM_FILTERS)
            # Linear
            logits = pooled @ out_weights + out_bias  # (B, C)

            # Softmax cross-entropy
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradient of loss w.r.t. logits
            grad_logits = probs.copy()
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B

            # Backward pass
            # out_weights gradient: pooled.T @ grad_logits
            grad_out_weights = pooled.T @ grad_logits + L2 * out_weights
            grad_out_bias = grad_logits.sum(axis=0)

            # grad_pooled = grad_logits @ out_weights.T
            grad_pooled = grad_logits @ out_weights.T  # (B, NUM_FILTERS)
            # grad_relu_out = grad_pooled / num_pos, broadcast to (B, NUM_FILTERS, num_pos)
            grad_relu_out = (grad_pooled / num_pos)[:, :, np.newaxis]  # (B, NUM_FILTERS, 1)
            # ReLU gradient
            grad_conv_out = grad_relu_out * (conv_out > 0)

            # grad_conv_tables: for each filter f, kernel k, byte value v, sum grad_conv_out[b, f, pos] where xb[b, pos+k] == v
            grad_conv_tables = np.zeros_like(conv_tables)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    # indices: xb[:, k:k+num_pos] -> (B, num_pos)
                    idx_bytes = xb[:, k:k + num_pos]  # (B, num_pos)
                    # grad_conv_out[:, f, :] is (B, num_pos)
                    # We need to accumulate over batch and positions for each byte value.
                    # Use np.add.at for unsorted segment sum.
                    # Flatten
                    flat_idx = idx_bytes.ravel()
                    flat_grad = grad_conv_out[:, f, :].ravel()
                    np.add.at(grad_conv_tables[f, k], flat_idx, flat_grad)
            grad_conv_tables += L2 * conv_tables

            grads = [grad_conv_tables, grad_out_weights, grad_out_bias]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= BETA1; m += (1 - BETA1) * gr
                v *= BETA2; v += (1 - BETA2) * gr * gr
                m_hat = m / (1 - BETA1 ** t)
                v_hat = v / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Write weights
    magic = 0x434F4E56  # 'CONV'
    out = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    out += conv_tables.astype("<f4").tobytes()
    out += out_weights.astype("<f4").tobytes()
    out += out_bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Each input record is 64 bytes; output is one byte (class 0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], num_filters = hd[2], kernel_size = hd[3], C = hd[4];
    if (d != 64 || kernel_size != 3 || C != 2 || num_filters <= 0 || num_filters > 256) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    int num_pos = d - kernel_size + 1;  // 62
    long expected = 20L + 4L * ((long)num_filters * kernel_size * 256 + (long)num_filters * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_tables = (const float *)(hd + 5);
    const float *out_weights = conv_tables + (long)num_filters * kernel_size * 256;
    const float *out_bias = out_weights + (long)num_filters * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pooled = (float *)malloc(num_filters * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Convolution + ReLU + global average pooling
        for (int f = 0; f < num_filters; f++) {
            float sum = 0.0f;
            for (int p = 0; p < num_pos; p++) {
                float acc = 0.0f;
                for (int kk = 0; kk < kernel_size; kk++) {
                    int byte_val = xi[p + kk];
                    acc += conv_tables[((long)f * kernel_size + kk) * 256 + byte_val];
                }
                if (acc > 0.0f) sum += acc;
            }
            pooled[f] = sum / num_pos;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float val = out_bias[c];
            for (int f = 0; f < num_filters; f++) {
                val += pooled[f] * out_weights[(long)f * C + c];
            }
            logits[c] = val;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(pooled);
    free(logits);
    return 0;
}
```