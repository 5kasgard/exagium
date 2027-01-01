```hypothesis
Family: label-cnn1d (tiny 1D CNN with 16 filters, kernel 3, global average pooling, linear head).
Why: The anomalies (spike, level shift, frequency change) are local temporal patterns that a linear model on per-byte z-scores cannot capture well. A small CNN learns shift-invariant detectors for these patterns while adding only ~1k parameters and ~3k FLOPs per item, keeping CPU cost extremely low.
Failure signal: If dev accuracy does not exceed label-linear by at least 0.5 percentage points, the inductive bias does not help for this task.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-byte z-score -> Conv1d(16 filters, kernel=3, pad=1) -> ReLU -> GlobalAvgPool -> Linear(2).
Weights format (little-endian):
  magic(0x434E4E31), d, C, F, K (int32 each)
  mean[d], std[d] (float32)
  conv_w[F][K], conv_b[F] (float32)
  linear_w[F][C], linear_b[C] (float32)
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 80
F = 16          # number of filters
K = 3           # kernel size
PAD = 1         # padding to keep length 64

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
    d = X.shape[1]
    C = card["classes"]
    assert d == 64 and C == 2 and all(t == "ordinal" for t in card["input"]["types"])

    rng = np.random.default_rng(SEED)

    # per-byte z-score normalization (like label-linear)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = ((X.astype(np.float32) - mean) / std)  # (n, d)

    # Initialize parameters
    # conv_w: (F, K), conv_b: (F,)
    conv_w = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    # linear_w: (F, C), linear_b: (C,)
    linear_w = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    linear_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, linear_w, linear_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    n = Xn.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (b, d)
            yy = y[idx]          # (b,)

            # Forward
            # Conv1d with padding=1: output (b, d, F)
            b = x.shape[0]
            x_pad = np.pad(x, ((0,0),(PAD,PAD)), mode='constant')  # (b, d+2)
            conv_out = np.zeros((b, d, F), dtype=np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += x_pad[:, k:k+d] * conv_w[f, k]
            conv_out += conv_b
            relu_out = np.maximum(conv_out, 0)
            # Global average pooling over time
            pooled = relu_out.mean(axis=1)   # (b, F)
            # Linear
            logits = pooled @ linear_w + linear_b   # (b, C)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b   # (b, C)

            # Backward linear
            grad_linear_w = pooled.T @ grad_logits          # (F, C)
            grad_linear_b = grad_logits.sum(axis=0)         # (C,)
            grad_pooled = grad_logits @ linear_w.T          # (b, F)

            # Backward pooling (average)
            grad_relu = grad_pooled[:, np.newaxis, :] / d   # (b, 1, F) -> broadcast to (b, d, F)

            # Backward ReLU
            grad_conv = grad_relu * (conv_out > 0)          # (b, d, F)

            # Backward conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                grad_conv_b[f] = grad_conv[:, :, f].sum()
                for k in range(K):
                    grad_conv_w[f, k] = (grad_conv[:, :, f] * x_pad[:, k:k+d]).sum()

            grads = [grad_conv_w, grad_conv_b, grad_linear_w, grad_linear_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, C, F, K)
    body = mean.tobytes() + std.tobytes()
    body += conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    body += linear_w.astype("<f4").tobytes() + linear_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record: d bytes (d=64). Output: one byte class index (0/1). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 16 || K != 3) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *linear_w = conv_b + F;
    const float *linear_b = linear_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *xn = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1d with padding=1 (pad with 0 because normalized mean=0)
        // We'll compute directly into conv_out[d][F]
        for (int f = 0; f < F; f++) {
            conv_b[f]; // bias added later
        }
        // Initialize conv_out with bias
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < F; f++) {
                conv_out[j * F + f] = conv_b[f];
            }
        }
        // Accumulate convolution
        for (int f = 0; f < F; f++) {
            for (int kj = 0; kj < K; kj++) {
                int src_start = kj; // because pad=1, so kernel index 0 aligns with input index -1 (pad)
                float w = conv_w[f * K + kj];
                for (int j = 0; j < d; j++) {
                    int input_idx = j + src_start - 1; // -1 because pad=1
                    float val = (input_idx >= 0 && input_idx < d) ? xn[input_idx] : 0.0f;
                    conv_out[j * F + f] += val * w;
                }
            }
        }
        // ReLU and accumulate for global average pooling
        for (int f = 0; f < F; f++) pooled[f] = 0.0f;
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < F; f++) {
                float v = conv_out[j * F + f];
                if (v < 0.0f) v = 0.0f;
                pooled[f] += v;
            }
        }
        for (int f = 0; f < F; f++) pooled[f] /= d;

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = linear_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * linear_w[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(xn); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```