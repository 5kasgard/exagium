```hypothesis
Family: label-tinyconv (tiny 1D CNN with per-position input normalization).
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) that a linear per-position model cannot capture well. A small convolutional layer (8 filters, kernel 5) with global average pooling adds weight sharing across time, learning shift-invariant detectors while keeping weights tiny (~65 KB) and inference fast (≈2k FLOPs/item).
Failure signal: If dev accuracy does not exceed label-linear, the anomalies may not be local or the kernel size/number of filters is insufficient.
```

```python
"""label-tinyconv: tiny 1D CNN with per-position normalization for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score lookup -> Conv1D(K=8, L=5) -> GlobalAvgPool -> Linear(2).
Exported weights: magic 0x54434E31, d, K, L, C; float32 T[d][256], W_conv[K][L], b_conv[K], W_lin[K][C], b_lin[C]."""
import json, math, struct, sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# Hyperparameters
K = 8          # number of filters
L = 5          # kernel size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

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
    rng = np.random.default_rng(SEED)

    # Per-position normalization lookup table
    mu = X.mean(axis=0).astype(np.float64)
    sigma = X.std(axis=0).astype(np.float64)
    sigma[sigma == 0] = 1.0
    T = np.zeros((d, 256), dtype=np.float32)
    for j in range(d):
        T[j] = ((np.arange(256, dtype=np.float32) - mu[j]) / sigma[j]).astype(np.float32)

    # Normalized training data
    Z = T[X]  # (n, d) float32
    n = Z.shape[0]
    out_len = d - L + 1
    Z_win = sliding_window_view(Z, window_shape=L, axis=1)  # (n, out_len, L)

    # Initialize parameters
    W_conv = rng.normal(0, math.sqrt(2.0 / L), size=(K, L)).astype(np.float32)
    b_conv = np.zeros(K, dtype=np.float32)
    W_lin = rng.normal(0, math.sqrt(2.0 / K), size=(K, C)).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]

    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z_win = Z_win[idx]          # (B, out_len, L)
            yy = y[idx]
            B = len(yy)

            # Forward
            conv_out = z_win @ W_conv.T + b_conv          # (B, out_len, K)
            conv_out = np.transpose(conv_out, (0, 2, 1))  # (B, K, out_len)
            pool = conv_out.mean(axis=2)                  # (B, K)
            logits = pool @ W_lin + b_lin                 # (B, C)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B                       # (B, C)

            # Backprop linear
            grad_W_lin = pool.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_lin.T             # (B, K)

            # Backprop pooling
            grad_conv_out = grad_pool[:, :, np.newaxis] / out_len  # (B, K, 1)

            # Backprop convolution
            # grad_W_conv = sum_{b,i} grad_conv_out[b,:,i] * z_win[b,i,:]
            grad_W_conv = np.sum(grad_conv_out[:, :, :, np.newaxis] * z_win[:, np.newaxis, :, :], axis=(0, 2)) + L2 * W_conv
            grad_b_conv = grad_conv_out.sum(axis=(0, 2))

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Pack weights
    magic = 0x54434E31  # 'TCN1'
    header = struct.pack("<5i", magic, d, K, L, C)
    out = header + T.astype("<f4").tobytes() \
              + W_conv.astype("<f4").tobytes() \
              + b_conv.astype("<f4").tobytes() \
              + W_lin.astype("<f4").tobytes() \
              + b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tinyconv inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0/1).
 * Weights format: int32 magic(0x54434E31), d, K, L, C; float32 T[d][256], W_conv[K][L], b_conv[K], W_lin[K][C], b_lin[C]. */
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (C != 2 || d != 64 || K <= 0 || L <= 0 || L > d) { fprintf(stderr, "bad header values\n"); return 3; }
    int out_len = d - L + 1;
    long expected = 20L + 4L * ((long)d * 256 + (long)K * L + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *W_conv = T + (long)d * 256;
    const float *b_conv = W_conv + (long)K * L;
    const float *W_lin = b_conv + K;
    const float *b_lin = W_lin + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * K * out_len);
    float *pool = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Per-position normalization via lookup
        for (int j = 0; j < d; j++) norm[j] = T[(long)j * 256 + xi[j]];

        // Convolution
        for (int f = 0; f < K; f++) {
            const float *wf = W_conv + (long)f * L;
            float bf = b_conv[f];
            for (int t = 0; t < out_len; t++) {
                float acc = bf;
                for (int l = 0; l < L; l++) acc += norm[t + l] * wf[l];
                conv_out[(long)f * out_len + t] = acc;
            }
        }

        // Global average pooling
        for (int f = 0; f < K; f++) {
            float sum = 0.0f;
            for (int t = 0; t < out_len; t++) sum += conv_out[(long)f * out_len + t];
            pool[f] = sum / out_len;
        }

        // Linear layer
        for (int c = 0; c < C; c++) scores[c] = b_lin[c];
        for (int f = 0; f < K; f++) {
            const float *wf = W_lin + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += pool[f] * wf[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(norm); free(conv_out); free(pool); free(scores);
    return 0;
}
```