```hypothesis
We propose a lightweight 1D CNN family (cnn1d) with one convolutional layer (16 filters, kernel size 5), global average pooling, and a linear classifier. This architecture captures local anomaly patterns (spikes, frequency changes) and global shifts while keeping inference cost low (~2000 multiply-adds per item). If dev accuracy does not exceed 0.97, the family is not competitive.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameters
OUT_CHANNELS = 16
KERNEL_SIZE = 5
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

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
    C = card["classes"]
    n, d = X.shape
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Per-position normalization
    mu = X.mean(axis=0).astype(np.float32)
    sigma = X.std(axis=0).astype(np.float32)
    sigma[sigma == 0] = 1.0
    X_norm = ((X.astype(np.float32) - mu) / sigma)[:, :, None]  # (n, 64, 1)

    # Initialize weights
    # conv_weight: (out_channels, kernel_size, in_channels=1)
    fan_in = KERNEL_SIZE
    conv_w = rng.normal(0, math.sqrt(2.0 / fan_in), size=(OUT_CHANNELS, KERNEL_SIZE, 1)).astype(np.float32)
    conv_b = np.zeros(OUT_CHANNELS, dtype=np.float32)
    # fc_weight: (out_channels, C)
    fan_in_fc = OUT_CHANNELS
    fc_w = rng.normal(0, math.sqrt(2.0 / fan_in_fc), size=(OUT_CHANNELS, C)).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    out_len = d - KERNEL_SIZE + 1  # valid convolution length = 60

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]  # (b, 64, 1)
            yy = y[idx]
            b = x.shape[0]

            # Forward
            # Convolution: (b, 64, 1) -> (b, out_len, OUT_CHANNELS)
            conv_out = np.zeros((b, out_len, OUT_CHANNELS), dtype=np.float32)
            for c in range(OUT_CHANNELS):
                w = conv_w[c, :, 0]  # (K,)
                for i in range(out_len):
                    conv_out[:, i, c] = np.dot(x[:, i:i+KERNEL_SIZE, 0], w)
            conv_out += conv_b
            relu_out = np.maximum(conv_out, 0)

            # Global average pooling
            pooled = relu_out.mean(axis=1)  # (b, OUT_CHANNELS)

            # FC
            logits = pooled @ fc_w + fc_b  # (b, C)

            # Softmax cross-entropy loss and gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b  # (b, C)

            # Backward FC
            grad_fc_w = pooled.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)

            # Backward pooling
            grad_pooled = grad_logits @ fc_w.T  # (b, OUT_CHANNELS)
            grad_relu = grad_pooled[:, None, :] / out_len  # (b, 1, OUT_CHANNELS)
            grad_relu = np.broadcast_to(grad_relu, (b, out_len, OUT_CHANNELS))
            grad_relu[relu_out == 0] = 0

            # Backward convolution
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for c in range(OUT_CHANNELS):
                grad_conv_b[c] = grad_relu[:, :, c].sum()
                for k in range(KERNEL_SIZE):
                    grad_conv_w[c, k, 0] = np.sum(grad_relu[:, :, c] * x[:, k:k+out_len, 0])
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] *= 0.9; m[i] += 0.1 * gr
                v[i] *= 0.999; v[i] += 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x434E4E31  # 'CNN1'
    # floats: mu[64], sigma[64], conv_w[OUT_CHANNELS*KERNEL_SIZE], conv_b[OUT_CHANNELS], fc_w[OUT_CHANNELS*C], fc_b[C]
    flat = np.concatenate([
        mu, sigma,
        conv_w.reshape(-1), conv_b,
        fc_w.reshape(-1), fc_b
    ]).astype('<f4')
    header = struct.pack('<5i', magic, d, OUT_CHANNELS, KERNEL_SIZE, C)
    open(sys.argv[4], 'wb').write(header + flat.tobytes())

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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], OC = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || OC != 16 || K != 5 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = 64 + 64 + OC*K + OC + OC*C + C;
    if (nw != 20 + expected_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *floats = (float *)(wb + 20);
    float *mu = floats;
    float *sigma = mu + 64;
    float *conv_w = sigma + 64;
    float *conv_b = conv_w + OC * K;
    float *fc_w = conv_b + OC;
    float *fc_b = fc_w + OC * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc((d - K + 1) * OC * sizeof(float));
    float *pooled = malloc(OC * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    int out_len = d - K + 1; // 60

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mu[j]) / sigma[j];
        }

        // Convolution + ReLU
        for (int c = 0; c < OC; c++) {
            const float *w = conv_w + c * K;
            for (int t = 0; t < out_len; t++) {
                float sum = conv_b[c];
                for (int kk = 0; kk < K; kk++) {
                    sum += x_norm[t + kk] * w[kk];
                }
                conv_out[t * OC + c] = sum > 0 ? sum : 0;
            }
        }

        // Global average pooling
        for (int c = 0; c < OC; c++) {
            float sum = 0;
            for (int t = 0; t < out_len; t++) {
                sum += conv_out[t * OC + c];
            }
            pooled[c] = sum / out_len;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int u = 0; u < OC; u++) {
                sum += pooled[u] * fc_w[u * C + c];
            }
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