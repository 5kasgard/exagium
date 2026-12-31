```hypothesis
Family: label-conv1d - a tiny 1D CNN with 8 filters of kernel size 5, global max pooling, and a linear output layer.
Anomalies (spikes, level shifts, frequency changes) create local patterns that convolutions can detect better than per-byte linear models.
If dev accuracy does not exceed label-linear by at least 1%, the family fails to capture useful temporal structure.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on tuning split (last 20% of train.in)
NUM_FILTERS = 8
KERNEL_SIZE = 5
LR = 1e-2
L2 = 1e-4
BATCH = 64
EPOCHS = 50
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    assert d == 64

    # Normalize bytes to [-1, 1]
    Xf = (X.astype(np.float32) - 127.5) / 127.5

    # Split last 20% for validation (not used in final training, but kept for reproducibility)
    n = Xf.shape[0]
    val_split = int(0.8 * n)
    # We will train on all data, but we keep the split for potential early stopping (not used here)

    rng = np.random.default_rng(SEED)

    # Initialize weights
    # W_conv: (NUM_FILTERS, KERNEL_SIZE)
    scale = math.sqrt(6.0 / (KERNEL_SIZE + NUM_FILTERS))
    W_conv = rng.uniform(-scale, scale, (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, dtype=np.float32)
    # Linear layer: (NUM_FILTERS, C)
    scale2 = math.sqrt(6.0 / (NUM_FILTERS + C))
    W_lin = rng.uniform(-scale2, scale2, (NUM_FILTERS, C)).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward_batch(x_batch):
        # x_batch: (B, 64)
        B = x_batch.shape[0]
        # Convolution: for each filter, slide over 60 positions (64-5+1)
        conv_out = np.zeros((B, NUM_FILTERS, 60), dtype=np.float32)
        for f in range(NUM_FILTERS):
            for k in range(KERNEL_SIZE):
                conv_out[:, f, :] += x_batch[:, k:k+60] * W_conv[f, k]
            conv_out[:, f, :] += b_conv[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global max pooling over time
        pooled = np.max(conv_out, axis=2)  # (B, NUM_FILTERS)
        # Linear
        logits = pooled @ W_lin + b_lin  # (B, C)
        return logits, pooled, conv_out

    def loss_and_grad(x_batch, y_batch):
        B = x_batch.shape[0]
        logits, pooled, conv_out = forward_batch(x_batch)
        # Softmax cross-entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        # Gradient on logits
        grad_logits = probs.copy()
        grad_logits[np.arange(B), y_batch] -= 1.0
        grad_logits /= B
        # Linear grads
        grad_W_lin = pooled.T @ grad_logits
        grad_b_lin = grad_logits.sum(axis=0)
        # Backprop to pooled
        grad_pooled = grad_logits @ W_lin.T
        # Backprop through max pooling
        grad_conv_out = np.zeros_like(conv_out)
        # For each filter and batch, find max positions
        max_pos = np.argmax(conv_out, axis=2)  # (B, NUM_FILTERS)
        for b in range(B):
            for f in range(NUM_FILTERS):
                grad_conv_out[b, f, max_pos[b, f]] = grad_pooled[b, f]
        # Backprop through ReLU
        grad_conv_out[conv_out <= 0] = 0.0
        # Backprop to W_conv, b_conv, and input (not needed)
        grad_W_conv = np.zeros_like(W_conv)
        grad_b_conv = np.zeros_like(b_conv)
        for f in range(NUM_FILTERS):
            for k in range(KERNEL_SIZE):
                grad_W_conv[f, k] = np.sum(grad_conv_out[:, f, :] * x_batch[:, k:k+60])
            grad_b_conv[f] = np.sum(grad_conv_out[:, f, :])
        # L2 regularization
        grad_W_conv += L2 * W_conv
        grad_b_conv += L2 * b_conv
        grad_W_lin += L2 * W_lin
        grad_b_lin += L2 * b_lin
        return [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = Xf[idx]
            y_batch = y[idx]
            grads = loss_and_grad(x_batch, y_batch)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    # Magic: 0x434E5631 ("CNV1")
    out = struct.pack("<5i", 0x434E5631, d, NUM_FILTERS, KERNEL_SIZE, C)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * ((long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + (long)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * F * 60);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Convert bytes to normalized floats on the fly
        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = (xi[j] - 127.5f) / 127.5f;

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float bf = b_conv[f];
            for (int t = 0; t < 60; t++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) {
                    sum += xf[t + kk] * wf[kk];
                }
                conv_out[f * 60 + t] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = conv_out[f * 60];
            for (int t = 1; t < 60; t++) {
                float v = conv_out[f * 60 + t];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * W_lin[f * C + c];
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