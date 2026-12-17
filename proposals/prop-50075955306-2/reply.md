```hypothesis
Family: label-cnn1d (tiny 1D CNN with weight sharing).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that are translation-invariant; 8 filters of size 3 capture these with ~100 parameters, global average pooling yields fixed-size features, and a linear head classifies. Expect higher dev accuracy than label-linear at similar or lower CPU cost.
Failure signal: Dev accuracy ≤ label-linear or inference instructions/item > 1.2× label-linear.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: input 64 bytes -> normalize to [-1,1] -> Conv1D(8 filters, kernel=3, stride=1, no padding) -> ReLU
-> GlobalAveragePool -> Linear(2) -> logits.
Exported as flat float32 arrays with a small header."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed, no tuning on dev)
FILTERS = 8
KERNEL = 3
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 20
NORM_MEAN = 127.5
NORM_SCALE = 127.5
MAGIC = 0x434E4E31  # "CNN1" little-endian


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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Normalize to [-1, 1]
    X = (X_bytes.astype(np.float32) - NORM_MEAN) / NORM_SCALE   # (n, 64)

    # Parameters
    rng = np.random.default_rng(SEED)
    # Conv: (F, K)
    W_conv = (rng.normal(0, math.sqrt(2.0 / KERNEL), (FILTERS, KERNEL))).astype(np.float32)
    b_conv = np.zeros(FILTERS, dtype=np.float32)
    # Linear: (F, C)
    W_lin = (rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, C))).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    # Precompute output length after conv (no padding)
    L_out = d - KERNEL + 1  # 62

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]                 # (B, 64)
            yy = y[idx]                # (B,)
            B = x.shape[0]

            # Forward conv: (B, L_out, F)
            conv_out = np.zeros((B, L_out, FILTERS), dtype=np.float32)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    conv_out[:, :, f] += x[:, k:k + L_out] * W_conv[f, k]
                conv_out[:, :, f] += b_conv[f]
            # ReLU
            relu_out = np.maximum(conv_out, 0.0)
            # Global average pool: (B, F)
            pooled = relu_out.mean(axis=1)
            # Linear logits: (B, C)
            logits = pooled @ W_lin + b_lin

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            probs /= B

            # Backprop linear
            grad_W_lin = pooled.T @ probs + L2 * W_lin
            grad_b_lin = probs.sum(axis=0)
            # Backprop pool
            grad_pooled = probs @ W_lin.T          # (B, F)
            # Backprop ReLU
            grad_relu = grad_pooled[:, None, :] / L_out   # (B, 1, F) broadcast to (B, L_out, F)
            grad_relu = grad_relu * (relu_out > 0)
            # Backprop conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    grad_W_conv[f, k] = (x[:, k:k + L_out] * grad_relu[:, :, f]).sum()
                grad_b_conv[f] = grad_relu[:, :, f].sum()
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * g * g
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    # Header: magic, d, C, FILTERS, KERNEL
    header = struct.pack("<5i", MAGIC, d, C, FILTERS, KERNEL)
    body = b"".join(p.astype("<f4").tobytes() for p in params)
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *W_conv = p; p += F * K;
    const float *b_conv = p; p += F;
    const float *W_lin = p; p += F * C;
    const float *b_lin = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_buf[64];
    float conv_out[62 * 8];  // L_out=62, F=8
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input to [-1, 1]
        for (int j = 0; j < d; j++) in_buf[j] = (xi[j] - 127.5f) / 127.5f;

        // Convolution + ReLU
        int L_out = d - K + 1;  // 62
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < L_out; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += in_buf[t + kk] * W_conv[f * K + kk];
                }
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < L_out; t++) sum += conv_out[t * F + f];
            pooled[f] = sum / L_out;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_lin[f * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```