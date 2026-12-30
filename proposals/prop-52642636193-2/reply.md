```hypothesis
Family: label-cnn1d (1D convolutional network with global average pooling).
Why: The anomaly patterns (spike, level shift, frequency change) are local temporal phenomena that a small 1D CNN can capture better than a linear model on independent bytes. The model has few parameters (≈200) so inference is fast and weights are small.
Failure: If dev accuracy does not exceed label-linear by at least 1% (absolute), the added complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN with global average pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score normalization -> Conv1d(1, 8, kernel=3, padding=1) -> ReLU
-> GlobalAvgPool -> Linear(8, 2). Adam lr=1e-3, L2=1e-4, batch=64, epochs=50, seed=1.
Weights format (little-endian):
  magic=0x434E4E31 ('CNN1'), d=64, F=8, K=3, C=2
  float32 mean[d], std[d]
  float32 conv_w[F][K], conv_b[F]
  float32 fc_w[C][F], fc_b[C]"""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
F = 8          # number of filters
K = 3          # kernel size
PADDING = 1    # padding = 1 to keep length 64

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
    assert d == 64 and C == 2

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Per-position normalization
    rng = np.random.default_rng(SEED)
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-8] = 1.0
    X = (X - mean) / std  # (n, d)

    # Initialize parameters
    # conv_w: (F, K)
    conv_w = rng.uniform(-1, 1, (F, K)).astype(np.float32) * math.sqrt(6.0 / K)
    conv_b = np.zeros(F, dtype=np.float32)
    # fc_w: (C, F)
    fc_w = rng.uniform(-1, 1, (C, F)).astype(np.float32) * math.sqrt(6.0 / F)
    fc_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]          # (b, d)
            yy = y[idx]         # (b,)

            # Forward
            # Conv1d with padding=1: output (b, F, d)
            b = x.shape[0]
            x_padded = np.pad(x, ((0,0), (PADDING, PADDING)), mode='constant')  # (b, d+2)
            conv_out = np.zeros((b, F, d), dtype=np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, f, :] += x_padded[:, k:k+d] * conv_w[f, k]
            conv_out += conv_b.reshape(1, F, 1)
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global average pooling
            pool_out = relu_out.mean(axis=2)  # (b, F)
            # Linear
            logits = pool_out @ fc_w.T + fc_b  # (b, C)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b  # (b, C)

            # Backward
            # fc_w, fc_b
            grad_fc_w = grad_logits.T @ pool_out + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            # pool_out gradient
            grad_pool = grad_logits @ fc_w  # (b, F)
            # ReLU gradient
            grad_relu = grad_pool[:, :, None] * (conv_out > 0)  # (b, F, d)
            # Conv gradient
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for k in range(K):
                    grad_conv_w[f, k] = np.sum(grad_relu[:, f, :] * x_padded[:, k:k+d])
                grad_conv_b[f] = np.sum(grad_relu[:, f, :])
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    # magic, d, F, K, C
    header = struct.pack("<5i", 0x434E4E31, d, F, K, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        fc_w.astype("<f4").tobytes() +
        fc_b.astype("<f4").tobytes()
    )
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || K != 3 || C != 2) { fprintf(stderr, "unsupported dims\n"); return 3; }
    // Expected weight size: header(20) + mean[64] + std[64] + conv_w[F*K] + conv_b[F] + fc_w[C*F] + fc_b[C]
    long expected = 20 + 4L * (2*d + F*K + F + C*F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(wbuf + 20);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *conv_w = ptr; ptr += F * K;
    const float *conv_b = ptr; ptr += F;
    const float *fc_w = ptr; ptr += C * F;
    const float *fc_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // Temporary buffers
    float xnorm[64];
    float conv_out[8][64];   // F=8, d=64
    float pool_out[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1d with padding=1
        for (int f = 0; f < F; f++) {
            float bias = conv_b[f];
            for (int j = 0; j < d; j++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1; // padding=1
                    float val = (idx >= 0 && idx < d) ? xnorm[idx] : 0.0f;
                    sum += val * conv_w[f * K + kk];
                }
                conv_out[f][j] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_out[f][j];
            pool_out[f] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * fc_w[c * F + f];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```