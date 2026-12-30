```hypothesis
We propose a 1D convolutional model (label-conv1d) that captures local temporal patterns (spikes, level shifts, frequency changes) better than the per-byte linear model. It uses per-position normalization, a small convolutional layer with ReLU, global average pooling, and a linear classifier. It should achieve higher accuracy on the dev set with only a modest increase in CPU cost (a few thousand operations per item). If the dev accuracy does not exceed label-linear by at least 0.5%, the model does not justify its complexity.
```

```python
"""label-conv1d: 1D convolutional anomaly detector for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-score -> Conv1d(K=8, kernel=5, stride=1) -> ReLU -> GlobalAvgPool -> Linear(2).
Trained with Adam (lr=1e-3, L2=1e-4), batch=64, epochs=50.
Weights exported as float32: magic, d, K, S, C, mean[d], std[d], conv_w[K*S], conv_b[K], lin_w[K*C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
K = 8          # number of filters
S = 5          # kernel size
LR = 1e-3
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
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Per-position normalization (z-score)
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std   # (n, d)

    # Initialize parameters
    # conv_w: (K, S), conv_b: (K,)
    conv_w = rng.normal(0, math.sqrt(2.0 / S), size=(K, S)).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    # lin_w: (K, C), lin_b: (C,)
    lin_w = rng.normal(0, math.sqrt(2.0 / K), size=(K, C)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    out_len = d - S + 1  # 60

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (b, d)
            yy = y[idx]          # (b,)
            b = x.shape[0]

            # Forward
            # Convolution: for each filter, slide over positions
            # We'll implement as matrix multiplication for simplicity (b, out_len, S) @ (K, S)^T -> (b, out_len, K)
            # Build Toeplitz matrix: (b, out_len, S)
            X_conv = np.lib.stride_tricks.sliding_window_view(x, S, axis=1)  # (b, out_len, S)
            # conv: (b, out_len, K)
            h = np.einsum('bij,kj->bik', X_conv, conv_w) + conv_b  # (b, out_len, K)
            h_relu = np.maximum(h, 0)
            # Global average pooling over time: (b, K)
            pool = h_relu.mean(axis=1)
            # Linear
            logits = pool @ lin_w + lin_b  # (b, C)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b  # (b, C)

            # Backward linear
            grad_lin_w = pool.T @ grad_logits + L2 * lin_w  # (K, C)
            grad_lin_b = grad_logits.sum(axis=0)            # (C,)
            grad_pool = grad_logits @ lin_w.T               # (b, K)

            # Backward pooling (average)
            grad_h_relu = grad_pool[:, None, :] / out_len   # (b, 1, K) -> broadcast to (b, out_len, K)

            # Backward ReLU
            grad_h = grad_h_relu * (h > 0)                  # (b, out_len, K)

            # Backward convolution
            # grad_conv_w: (K, S) = sum_b sum_t grad_h[b,t,k] * X_conv[b,t,:]
            grad_conv_w = np.einsum('bik,bij->kj', grad_h, X_conv) + L2 * conv_w
            grad_conv_b = grad_h.sum(axis=(0, 1))           # (K,)

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * gr * gr
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    # Magic: 0x434E5631 ("CNV1")
    header = struct.pack("<5i", 0x434E5631, d, K, S, C)
    # mean[d], std[d], conv_w[K*S], conv_b[K], lin_w[K*C], lin_b[C]
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], S = hd[3], C = hd[4];
    if (d != 64 || C != 2 || K <= 0 || S <= 0 || S > d) { fprintf(stderr, "bad dims\n"); return 3; }
    int out_len = d - S + 1;
    long expected = 20L + 4L * (d + d + (long)K * S + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)K * S;
    const float *lin_w  = conv_b + K;
    const float *lin_b  = lin_w  + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *h = malloc(out_len * K * sizeof(float));
    float *pool = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution + ReLU
        for (int t = 0; t < out_len; t++) {
            for (int f = 0; f < K; f++) {
                float sum = conv_b[f];
                for (int s = 0; s < S; s++) {
                    sum += xn[t + s] * conv_w[f * S + s];
                }
                h[t * K + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < K; f++) {
            float sum = 0.0f;
            for (int t = 0; t < out_len; t++) sum += h[t * K + f];
            pool[f] = sum / out_len;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < K; f++) sum += pool[f] * lin_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(xn); free(h); free(pool); free(logits);
    if (x) free(x);
    return 0;
}
```