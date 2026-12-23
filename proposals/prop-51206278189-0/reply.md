```hypothesis
Family: label-conv1d. A tiny 1D CNN (8 filters, kernel 3) with global average pooling captures local temporal anomalies (spikes, frequency shifts) better than linear models. If dev accuracy doesn't beat label-linear, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 12345
NUM_FILTERS = 8
KERNEL_SIZE = 3
LR = 1e-3
EPOCHS = 50
BATCH_SIZE = 64
L2 = 1e-4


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
    n, d = X_bytes.shape
    assert d == 64

    # Normalize to [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5

    rng = np.random.default_rng(SEED)
    # Conv weights: (num_filters, kernel_size)
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), size=(NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, dtype=np.float32)
    # Dense weights: (num_filters, 2)
    W_dense = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), size=(NUM_FILTERS, 2)).astype(np.float32)
    b_dense = np.zeros(2, dtype=np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH_SIZE):
            idx = order[s:s + BATCH_SIZE]
            x_batch = X[idx]
            y_batch = y[idx]
            B = x_batch.shape[0]

            # Pad for convolution (padding=1)
            x_pad = np.pad(x_batch, ((0, 0), (1, 1)), mode='constant')  # (B, 66)

            # Forward conv
            conv_out = np.zeros((B, 64, NUM_FILTERS), dtype=np.float32)
            for f in range(NUM_FILTERS):
                w = W_conv[f]
                conv_out[:, :, f] = (x_pad[:, :64] * w[0] + x_pad[:, 1:65] * w[1] + x_pad[:, 2:66] * w[2]) + b_conv[f]

            relu_out = np.maximum(conv_out, 0)
            gap = relu_out.mean(axis=1)  # (B, NUM_FILTERS)
            logits = gap @ W_dense + b_dense  # (B, 2)

            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs.copy()
            grad_logits[np.arange(B), y_batch] -= 1.0
            grad_logits /= B

            # Backprop dense
            grad_W_dense = gap.T @ grad_logits + L2 * W_dense
            grad_b_dense = grad_logits.sum(axis=0)
            grad_gap = grad_logits @ W_dense.T  # (B, NUM_FILTERS)

            # Backprop GAP
            grad_relu = grad_gap[:, :, np.newaxis] / 64.0  # (B, NUM_FILTERS, 1)
            # Backprop ReLU
            grad_conv = grad_relu * (conv_out > 0)  # (B, 64, NUM_FILTERS)

            # Backprop Conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(NUM_FILTERS):
                g = grad_conv[:, :, f]  # (B, 64)
                grad_W_conv[f, 0] = np.sum(x_pad[:, :64] * g) + L2 * W_conv[f, 0]
                grad_W_conv[f, 1] = np.sum(x_pad[:, 1:65] * g) + L2 * W_conv[f, 1]
                grad_W_conv[f, 2] = np.sum(x_pad[:, 2:66] * g) + L2 * W_conv[f, 2]
                grad_b_conv[f] = np.sum(g)

            grads = [grad_W_conv, grad_b_conv, grad_W_dense, grad_b_dense]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    magic = 0x434F4E56  # 'CONV'
    out = struct.pack("<3I", magic, NUM_FILTERS, KERNEL_SIZE)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_dense.astype("<f4").tobytes()
    out += b_dense.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N */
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int num_filters = (int)hd[1];
    int kernel_size = (int)hd[2];
    if (kernel_size != 3) { fprintf(stderr, "kernel size must be 3\n"); return 3; }

    const float *ptr = (const float *)(hd + 3);
    const float *W_conv = ptr; ptr += num_filters * kernel_size;
    const float *b_conv = ptr; ptr += num_filters;
    const float *W_dense = ptr; ptr += num_filters * 2;
    const float *b_dense = ptr; ptr += 2;

    long expected = 12 + 4L * (num_filters * kernel_size + num_filters + num_filters * 2 + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *conv_out = malloc(64 * num_filters * sizeof(float));
    float *gap = malloc(num_filters * sizeof(float));
    float *logits = malloc(2 * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Normalize to [-1, 1]
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (xi[j] - 127.5f) / 127.5f;

        // Conv1D with padding=1
        for (int f = 0; f < num_filters; f++) {
            const float *w = W_conv + f * 3;
            float bias = b_conv[f];
            for (int t = 0; t < 64; t++) {
                float sum = bias;
                if (t > 0) sum += xf[t-1] * w[0];
                sum += xf[t] * w[1];
                if (t < 63) sum += xf[t+1] * w[2];
                conv_out[t * num_filters + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < num_filters; f++) {
            float s = 0;
            for (int t = 0; t < 64; t++) s += conv_out[t * num_filters + f];
            gap[f] = s / 64.0f;
        }

        // Dense
        for (int c = 0; c < 2; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < num_filters; f++) sum += gap[f] * W_dense[f * 2 + c];
            logits[c] = sum;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```