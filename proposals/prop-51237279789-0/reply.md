```hypothesis
Family: label-conv1d (1D convolution + global average pooling + linear).
Why: The anomalies are local (spikes) or spectral (frequency changes) in a 64-sample sinusoid; a small convolutional layer with width-5 filters can detect these patterns better than per-position logistic regression, while adding only ~200 parameters. Global average pooling yields translation invariance and a fixed-size representation.
Failure signal: Dev accuracy ≤ label-linear (≈0.90) or inference cost > 2× label-linear.
```

```python
"""label-conv1d: 1D convolution (K filters, width F) + ReLU + global average pooling + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x434F4E56, int32 d,K,F,C; float32 mean[d], std[d], W_conv[K*F], b_conv[K], W_lin[C*K], b_lin[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on tuning split (last 20% of train.in)
K = 8          # number of filters
F = 5          # filter width
LR = 0.01
EPOCHS = 50
BATCH = 64
L2 = 1e-4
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
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position normalization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = (X.astype(np.float32) - mean) / std  # (n, d)

    rng = np.random.default_rng(SEED)
    # He initialization for ReLU
    W_conv = rng.normal(0, math.sqrt(2.0 / F), size=(K, F)).astype(np.float32)
    b_conv = np.zeros(K, dtype=np.float32)
    W_lin = rng.normal(0, math.sqrt(2.0 / K), size=(C, K)).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    out_len = d - F + 1

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]          # (b, d)
            y_batch = y[idx]
            b = x.shape[0]

            # im2col via sliding window view (numpy >=1.20)
            col = np.lib.stride_tricks.sliding_window_view(x, F, axis=1)  # (b, out_len, F)

            # Forward
            conv_out = np.einsum('bij,kj->bik', col, W_conv) + b_conv   # (b, out_len, K)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=1)                             # (b, K)
            logits = pool_out @ W_lin.T + b_lin                          # (b, C)

            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(b), y_batch] -= 1.0
            grad_logits /= b

            # Backprop
            grad_W_lin = grad_logits.T @ pool_out + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_lin                              # (b, K)

            grad_relu = grad_pool[:, None, :] / out_len                  # (b, 1, K)
            grad_relu = grad_relu * (conv_out > 0)                       # (b, out_len, K)

            grad_W_conv = np.einsum('bik,bij->kj', grad_relu, col) + L2 * W_conv
            grad_b_conv = grad_relu.sum(axis=(0, 1))

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    magic = 0x434F4E56  # 'CONV'
    out = struct.pack("<5i", magic, d, K, F, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K <= 0 || F <= 0 || F > d || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int out_len = d - F + 1;
    long expected = 20 + (long)d * 2 * 4 + (long)K * F * 4 + (long)K * 4 + (long)C * K * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    float *mean = (float *)(hd + 5);
    float *std  = mean + d;
    float *W_conv = std + d;
    float *b_conv = W_conv + (long)K * F;
    float *W_lin  = b_conv + K;
    float *b_lin  = W_lin + (long)C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float pool[16];   // K <= 16 in practice
    float logits[2];  // C = 2

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = (xi[j] - mean[j]) / std[j];

        // Convolution + ReLU + accumulate for average pooling
        for (int f = 0; f < K; f++) pool[f] = 0.0f;
        for (int t = 0; t < out_len; t++) {
            for (int f = 0; f < K; f++) {
                float sum = b_conv[f];
                for (int u = 0; u < F; u++) {
                    sum += xf[t + u] * W_conv[(long)f * F + u];
                }
                if (sum > 0.0f) pool[f] += sum;
            }
        }
        for (int f = 0; f < K; f++) pool[f] /= out_len;

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < K; f++) {
                sum += pool[f] * W_lin[(long)c * K + f];
            }
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```