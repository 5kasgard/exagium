```hypothesis
Family: label-cnn1d (1D CNN with one convolutional layer, global average pooling, linear classifier).
Why: Anomalies (spike, level shift, frequency change) are local temporal patterns; a tiny 1D CNN captures them better than per-byte linear models while staying extremely cheap (~3k multiply-adds/item).
Failure: If dev accuracy does not beat label-linear by ≥0.5 pp, the hypothesis is invalid.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
K = 16          # number of filters
KERNEL = 3
LR = 1e-3
BATCH = 64
EPOCHS = 20
SEED = 1

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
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
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5  # (n, 64)
    X = X[:, :, None]  # (n, 64, 1)

    rng = np.random.default_rng(SEED)
    # Conv weights: (K, KERNEL)
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL), size=(K, KERNEL)).astype(np.float32)
    b_conv = np.zeros(K, dtype=np.float32)
    # Dense weights: (K, 2)
    W_dense = rng.normal(0, math.sqrt(2.0 / K), size=(K, 2)).astype(np.float32)
    b_dense = np.zeros(2, dtype=np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]  # (b, 64, 1)
            yy = y[idx]
            b = x.shape[0]

            # Forward
            conv_out = np.zeros((b, 62, K), dtype=np.float32)
            for k in range(K):
                for i in range(62):
                    conv_out[:, i, k] = np.sum(x[:, i:i + KERNEL, 0] * W_conv[k], axis=1)
            conv_out += b_conv
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=1)  # (b, K)
            logits = pool_out @ W_dense + b_dense  # (b, 2)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b  # (b, 2)

            # Backprop dense
            grad_W_dense = pool_out.T @ grad_logits
            grad_b_dense = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_dense.T  # (b, K)

            # Backprop pooling
            grad_relu = grad_pool[:, None, :] / 62.0  # (b, 1, K)
            grad_relu[relu_out == 0] = 0

            # Backprop conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for k in range(K):
                grad_b_conv[k] = grad_relu[:, :, k].sum()
                for i in range(62):
                    for j in range(KERNEL):
                        grad_W_conv[k, j] += np.sum(x[:, i + j, 0] * grad_relu[:, i, k])

            grads = [grad_W_conv, grad_b_conv, grad_W_dense, grad_b_dense]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    magic = 0x434E4E31  # "CNN1"
    out = struct.pack("<4i", magic, K, KERNEL, 2)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_dense.astype("<f4").tobytes()
    out += b_dense.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int K = hd[1], KERNEL = hd[2], C = hd[3];
    if (C != 2 || KERNEL != 3 || K <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * ((long)K * KERNEL + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_conv = (const float *)(hd + 4);
    const float *b_conv = W_conv + (long)K * KERNEL;
    const float *W_dense = b_conv + K;
    const float *b_dense = W_dense + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *conv_out = malloc(sizeof(float) * 62 * K);
    float *pool_out = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        float input[64];
        for (int j = 0; j < 64; j++) {
            input[j] = (xi[j] - 127.5f) / 127.5f;
        }

        for (int f = 0; f < K; f++) {
            const float *w = W_conv + f * KERNEL;
            float b = b_conv[f];
            for (int t = 0; t < 62; t++) {
                float sum = b;
                for (int jj = 0; jj < KERNEL; jj++) {
                    sum += input[t + jj] * w[jj];
                }
                conv_out[t * K + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        for (int f = 0; f < K; f++) {
            float sum = 0.0f;
            for (int t = 0; t < 62; t++) {
                sum += conv_out[t * K + f];
            }
            pool_out[f] = sum / 62.0f;
        }

        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < K; f++) {
                sum += pool_out[f] * W_dense[f * C + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(conv_out);
    free(pool_out);
    free(logits);
    return 0;
}
```