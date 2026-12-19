```hypothesis
Family: label-conv1d (1D convolutional network with global max pooling).
Why: Anomalies are local temporal patterns (spike, level shift, frequency change). Convolutional filters detect these patterns at any position; global max pooling gives translation invariance. The model is tiny (8 filters, kernel 3) and fast (O(64*8*3) ops/item).
Failure: Dev accuracy ≤ label-linear or inference cost >2× label-linear.
```
```python
"""label-conv1d: 1D conv + global max pool + linear for fixed-size byte items.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Weights format (little-endian):
  magic: 0x434E5631 ('CNV1')
  int32: d, F, K, C   (d=64, F=8 filters, K=3 kernel, C=2 classes)
  float32: mean[d], std[d]
  float32: conv_w[F][K], conv_b[F]
  float32: lin_w[F][C], lin_b[C]
Deterministic (seed 1), single thread, numpy only."""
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
PAD = 1        # padding to keep length 64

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

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Normalization per position
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std   # (n, d)

    # Initialize weights
    conv_w = rng.normal(0, math.sqrt(2.0 / (K * 1)), (F, K)).astype(np.float32)  # He init
    conv_b = np.zeros(F, np.float32)
    lin_w = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (B, d)
            yy = y[idx]         # (B,)
            B = x.shape[0]

            # Forward
            # Conv: pad x with zeros on both sides (since normalized, zero is mean)
            x_pad = np.pad(x, ((0,0), (PAD, PAD)), mode='constant')  # (B, d+2)
            # conv_out[b, f, t] = sum_k x_pad[b, t+k] * conv_w[f, k] + conv_b[f]
            conv_out = np.zeros((B, F, d), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, f, :] += x_pad[:, k:k+d] * conv_w[f, k]
                conv_out[:, f, :] += conv_b[f]
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global max pool over time
            pool_out = relu_out.max(axis=2)   # (B, F)
            # Linear
            logits = pool_out @ lin_w + lin_b  # (B, C)

            # Softmax cross-entropy gradient
            max_logit = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logit)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B   # (B, C)

            # Backprop linear
            grad_lin_w = pool_out.T @ grad_logits + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ lin_w.T   # (B, F)

            # Backprop max pool: route gradient to max positions
            grad_relu = np.zeros_like(relu_out)
            for b in range(B):
                for f in range(F):
                    t_max = np.argmax(relu_out[b, f])
                    grad_relu[b, f, t_max] = grad_pool[b, f]

            # Backprop ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backprop conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for k in range(K):
                    grad_conv_w[f, k] = (grad_conv[:, f, :] * x_pad[:, k:k+d]).sum() + L2 * conv_w[f, k]
                grad_conv_b[f] = grad_conv[:, f, :].sum()

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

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
    header = struct.pack("<5i", 0x434E5631, d, F, K, C)
    # mean[d], std[d]
    body = mean.astype("<f4").tobytes() + std.astype("<f4").tobytes()
    # conv_w[F][K], conv_b[F]
    body += params[0].astype("<f4").tobytes() + params[1].astype("<f4").tobytes()
    # lin_w[F][C], lin_b[C]
    body += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d infer.c: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format: magic 0x434E5631, int32 d,F,K,C; float32 mean[d], std[d],
 *   conv_w[F][K], conv_b[F], lin_w[F][C], lin_b[C]. */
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
    if (hd[0] != 0x434E5631) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "bad architecture\n"); return 3; }
    // Expected float count: mean[d] + std[d] + conv_w[F*K] + conv_b[F] + lin_w[F*C] + lin_b[C]
    long expected_floats = 2L*d + (long)F*K + F + (long)F*C + C;
    if (nw != 20 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *fp = (const float *)(hd + 5);
    const float *mean = fp; fp += d;
    const float *std = fp; fp += d;
    const float *conv_w = fp; fp += (long)F * K;
    const float *conv_b = fp; fp += F;
    const float *lin_w = fp; fp += (long)F * C;
    const float *lin_b = fp;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc((long)F * d * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution with padding=1 (zero padding)
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1; // because padding=1
                    if (idx >= 0 && idx < d) {
                        sum += x_norm[idx] * conv_w[f * K + kk];
                    }
                }
                conv_out[f * d + t] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float maxv = conv_out[f * d];
            for (int t = 1; t < d; t++) {
                float v = conv_out[f * d + t];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * lin_w[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(x_norm); free(conv_out); free(pool_out); free(logits);
    if (x) free(x);
    free(wb);
    return 0;
}
```