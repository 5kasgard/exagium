```hypothesis
We propose a tiny 1D CNN family (label-tinycnn) with 4 filters of width 5, global average pooling, and a linear classifier. This should capture local temporal patterns (spikes, frequency changes) better than a linear model on raw bytes, while remaining extremely fast and small. If dev accuracy does not exceed label-linear by at least 0.5%, the family does not justify its complexity.
```

```python
"""Tiny 1D CNN for anomaly detection: 4 filters of width 5, global average pooling, linear output.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
EPOCHS = 50
NUM_FILTERS = 4
FILTER_SIZE = 5
NUM_CLASSES = 2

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
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Normalize bytes to [-1, 1] (original signal range [-4,4] mapped to [0,255])
    X_norm = (X.astype(np.float32) - 127.5) / 127.5  # shape (n, 64)

    rng = np.random.default_rng(SEED)
    # Conv weights: (num_filters, filter_size)
    W_conv = rng.normal(0, math.sqrt(2.0 / FILTER_SIZE), (NUM_FILTERS, FILTER_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    # Linear weights: (num_filters, num_classes)
    W_lin = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, NUM_CLASSES)).astype(np.float32)
    b_lin = np.zeros(NUM_CLASSES, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    out_len = d - FILTER_SIZE + 1  # 60

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]          # (B, 64)
            yy = y[idx]              # (B,)
            B = x.shape[0]

            # Forward conv: (B, out_len, num_filters)
            conv_out = np.zeros((B, out_len, NUM_FILTERS), np.float32)
            for f in range(NUM_FILTERS):
                for i in range(FILTER_SIZE):
                    conv_out[:, :, f] += x[:, i:i+out_len] * W_conv[f, i]
                conv_out[:, :, f] += b_conv[f]
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global average pooling: (B, num_filters)
            pooled = relu_out.mean(axis=1)
            # Linear
            logits = pooled @ W_lin + b_lin  # (B, 2)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            probs /= B  # (B, 2)

            # Backprop linear
            grad_W_lin = pooled.T @ probs + L2 * W_lin
            grad_b_lin = probs.sum(axis=0)
            grad_pooled = probs @ W_lin.T  # (B, num_filters)

            # Backprop pooling (average)
            grad_relu = grad_pooled[:, None, :] / out_len  # (B, 1, num_filters) broadcast to (B, out_len, num_filters)
            # Backprop ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backprop conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(NUM_FILTERS):
                grad_b_conv[f] = grad_conv[:, :, f].sum()
                for i in range(FILTER_SIZE):
                    grad_W_conv[f, i] = (x[:, i:i+out_len] * grad_conv[:, :, f]).sum()
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    magic = 0x434E5954  # "TYNC" little-endian
    out = struct.pack("<5i", magic, d, NUM_FILTERS, FILTER_SIZE, NUM_CLASSES)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Tiny 1D CNN inference: ./infer weights.bin in.rec N */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E5954) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], num_filters = hd[2], filter_size = hd[3], num_classes = hd[4];
    if (d != 64 || num_filters != 4 || filter_size != 5 || num_classes != 2) {
        fprintf(stderr, "unexpected architecture parameters\n"); return 3;
    }
    int out_len = d - filter_size + 1; // 60
    size_t expected = 20
        + (size_t)num_filters * filter_size * 4
        + (size_t)num_filters * 4
        + (size_t)num_filters * num_classes * 4
        + (size_t)num_classes * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + (size_t)num_filters * filter_size;
    const float *W_lin = b_conv + num_filters;
    const float *b_lin = W_lin + (size_t)num_filters * num_classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc((size_t)out_len * num_filters * sizeof(float));
    float *pooled = malloc((size_t)num_filters * sizeof(float));
    float *logits = malloc((size_t)num_classes * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize to [-1,1]
        float xnorm[64];
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - 127.5f) / 127.5f;

        // Conv + ReLU
        for (int f = 0; f < num_filters; f++) {
            const float *wf = W_conv + f * filter_size;
            float bf = b_conv[f];
            for (int p = 0; p < out_len; p++) {
                float sum = bf;
                for (int u = 0; u < filter_size; u++) sum += xnorm[p + u] * wf[u];
                conv_out[p * num_filters + f] = sum > 0 ? sum : 0;
            }
        }

        // Global average pooling
        for (int f = 0; f < num_filters; f++) {
            float sum = 0;
            for (int p = 0; p < out_len; p++) sum += conv_out[p * num_filters + f];
            pooled[f] = sum / out_len;
        }

        // Linear
        for (int c = 0; c < num_classes; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < num_filters; f++) sum += pooled[f] * W_lin[f * num_classes + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < num_classes; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(wb); free(x); free(conv_out); free(pooled); free(logits);
    return 0;
}
```