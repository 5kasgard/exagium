```hypothesis
Family: label-conv1d. A tiny 1D CNN (16 filters, kernel=3, ReLU, global average pooling, linear) exploits local temporal patterns (spikes, level shifts, frequency changes) that a linear model misses. Training uses the same Adam/L2 schedule as label-linear but on raw byte sequences. If dev accuracy does not exceed label-linear by >0.5%, the convolutional inductive bias is not helping for this anomaly type.
```

```python
"""label-conv1d: 1D convolution + global average pooling + linear for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format (little-endian):
  magic: uint32 = 0x434E5631 ('CNV1')
  num_filters: uint16, kernel_size: uint16, input_len: uint16, num_classes: uint16
  filter_weights: float32[num_filters][kernel_size]
  filter_bias: float32[num_filters]
  linear_weights: float32[num_filters][num_classes]
  linear_bias: float32[num_classes]"""
import json, math, struct, sys

import numpy as np

NUM_FILTERS = 16
KERNEL_SIZE = 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    n, L = X_bytes.shape
    assert L == 64

    # Normalize input to roughly [-1, 1] using the card's quantization formula inverse
    # (x+4)/8*255 -> x = byte/255*8 - 4
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0  # shape (n, 64)

    rng = np.random.default_rng(SEED)

    # He initialization for conv filters
    fan_in = KERNEL_SIZE
    W_conv = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)

    # Linear layer
    fan_in_lin = NUM_FILTERS
    W_lin = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / fan_in_lin)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def conv1d_same(x, W, b):
        # x: (batch, L), W: (F, K), b: (F,)
        # returns (batch, F, L)
        batch, L = x.shape
        F, K = W.shape
        pad = K // 2
        x_pad = np.pad(x, ((0, 0), (pad, pad)), mode='constant')
        out = np.zeros((batch, F, L), np.float32)
        for f in range(F):
            for k in range(K):
                out[:, f, :] += x_pad[:, k:k+L] * W[f, k]
            out[:, f, :] += b[f]
        return out

    def forward(x):
        # x: (batch, L)
        h = conv1d_same(x, W_conv, b_conv)          # (batch, F, L)
        h = np.maximum(h, 0)                        # ReLU
        h_pool = h.mean(axis=2)                     # (batch, F)
        logits = h_pool @ W_lin + b_lin             # (batch, C)
        return logits, h, h_pool

    def softmax_grad(logits, y_idx):
        # logits: (batch, C), y_idx: (batch,)
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs / len(y_idx)  # (batch, C)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, h, h_pool = forward(xb)
            g_logits = softmax_grad(logits, yb)               # (batch, C)

            # Linear gradients
            g_W_lin = h_pool.T @ g_logits + L2 * W_lin        # (F, C)
            g_b_lin = g_logits.sum(axis=0)                    # (C,)

            # Pooling gradient: (batch, F) <- g_logits @ W_lin.T
            g_h_pool = g_logits @ W_lin.T                     # (batch, F)

            # ReLU gradient
            g_h = g_h_pool[:, :, None] * (h > 0)              # (batch, F, L)

            # Conv gradients
            # g_W_conv[f, k] = sum_batch sum_t g_h[b, f, t] * x_pad[b, t+k]
            # g_b_conv[f] = sum_batch sum_t g_h[b, f, t]
            batch_size = xb.shape[0]
            pad = KERNEL_SIZE // 2
            x_pad = np.pad(xb, ((0, 0), (pad, pad)), mode='constant')
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            for f in range(NUM_FILTERS):
                g_b_conv[f] = g_h[:, f, :].sum()
                for k in range(KERNEL_SIZE):
                    g_W_conv[f, k] = np.sum(g_h[:, f, :] * x_pad[:, k:k+L])
            g_W_conv += L2 * W_conv

            grads = [g_W_conv, g_b_conv, g_W_lin, g_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x434E5631  # 'CNV1'
    header = struct.pack("<IHHHH", magic, NUM_FILTERS, KERNEL_SIZE, L, C)
    body = (W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_lin.astype("<f4").tobytes() +
            b_lin.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (quantized samples). Output record: 1 byte (class 0/1).
 * Weights format (little-endian):
 *   uint32 magic = 0x434E5631 ('CNV1')
 *   uint16 num_filters, kernel_size, input_len, num_classes
 *   float32 filter_weights[num_filters][kernel_size]
 *   float32 filter_bias[num_filters]
 *   float32 linear_weights[num_filters][num_classes]
 *   float32 linear_bias[num_classes] */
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
    if (nw < 10) { fprintf(stderr, "bad weights\n"); return 3; }

    uint32_t magic = wbuf[0] | wbuf[1]<<8 | wbuf[2]<<16 | (uint32_t)wbuf[3]<<24;
    if (magic != 0x434E5631) { fprintf(stderr, "bad magic\n"); return 3; }
    uint16_t num_filters = wbuf[4] | wbuf[5]<<8;
    uint16_t kernel_size = wbuf[6] | wbuf[7]<<8;
    uint16_t input_len = wbuf[8] | wbuf[9]<<8;
    uint16_t num_classes = wbuf[10] | wbuf[11]<<8;
    if (num_classes != 2 || input_len != 64 || kernel_size != 3 || num_filters != 16) {
        fprintf(stderr, "unexpected architecture parameters\n"); return 3;
    }

    size_t expected = 12
        + num_filters * kernel_size * 4
        + num_filters * 4
        + num_filters * num_classes * 4
        + num_classes * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(wbuf + 12);
    const float *W_conv = ptr; ptr += num_filters * kernel_size;
    const float *b_conv = ptr; ptr += num_filters;
    const float *W_lin = ptr; ptr += num_filters * num_classes;
    const float *b_lin = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(num_filters * input_len * sizeof(float));
    float *pool_out = malloc(num_filters * sizeof(float));
    float *logits = malloc(num_classes * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != input_len) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, input_len); return 3; }

        // Dequantize: (byte/255)*8 - 4
        float xf[64];
        for (int j = 0; j < input_len; j++) xf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        // Convolution with same padding (pad=1)
        int pad = kernel_size / 2;
        for (int f = 0; f < num_filters; f++) {
            float bias = b_conv[f];
            for (int t = 0; t < input_len; t++) {
                float sum = bias;
                for (int kk = 0; kk < kernel_size; kk++) {
                    int idx = t + kk - pad;
                    float val = (idx >= 0 && idx < input_len) ? xf[idx] : 0.0f;
                    sum += val * W_conv[f * kernel_size + kk];
                }
                conv_out[f * input_len + t] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < num_filters; f++) {
            float sum = 0;
            for (int t = 0; t < input_len; t++) sum += conv_out[f * input_len + t];
            pool_out[f] = sum / input_len;
        }

        // Linear layer
        for (int c = 0; c < num_classes; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < num_filters; f++) sum += pool_out[f] * W_lin[f * num_classes + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(wbuf); free(x); free(conv_out); free(pool_out); free(logits);
    return 0;
}
```