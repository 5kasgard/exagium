```hypothesis
Family: label-cnn1d. A tiny 1D CNN with 8 filters of kernel size 5, global max pooling, and a linear classifier. The anomalies (spike, level shift, frequency change) are local temporal patterns that convolutions can detect with translation invariance, while the linear model treats each position independently. The model has only ~66 parameters, so it trains fast and is unlikely to overfit. If dev accuracy does not exceed label-linear, it suggests the anomalies are not translation-invariant or the linear model already captures them via position-specific weights.
```

```python
"""label-cnn1d: 1D CNN with global max pooling for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, struct, sys, math

import numpy as np

# Hyperparameters
SEED = 1
NUM_FILTERS = 8
KERNEL_SIZE = 5
BATCH_SIZE = 64
EPOCHS = 100
LR = 1e-3
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
L2 = 1e-4
MAGIC = 0x314E4E43  # "CNN1" little-endian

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

    # Normalize to [-1, 1] (mean 127.5, scale 127.5)
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # conv_w: (F, K)
    conv_w = (rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE))).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    # fc_w: (F, C)
    fc_w = (rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    # Adam moments
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Pre-allocate buffers for max-pool argmax (batch, F)
    pool_argmax = np.empty((BATCH_SIZE, NUM_FILTERS), dtype=np.int32)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH_SIZE):
            idx = order[s:s + BATCH_SIZE]
            bsz = len(idx)
            x = X[idx]          # (bsz, 64)
            yy = y[idx]         # (bsz,)

            # ---- Forward ----
            # Pad: (bsz, 64) -> (bsz, 68)
            x_pad = np.pad(x, ((0,0),(2,2)), mode='constant')
            # Sliding windows: (bsz, 64, 5)
            x_col = np.lib.stride_tricks.sliding_window_view(x_pad, window_shape=KERNEL_SIZE, axis=1)
            x_col_flat = x_col.reshape(-1, KERNEL_SIZE)          # (bsz*64, 5)

            # Convolution: (bsz*64, 5) @ (5, F) -> (bsz*64, F)
            conv_out_flat = x_col_flat @ conv_w.T + conv_b       # (bsz*64, F)
            conv_out = conv_out_flat.reshape(bsz, 64, NUM_FILTERS)
            relu_out = np.maximum(conv_out, 0)

            # Global max pool over time
            pool_out = relu_out.max(axis=1)                      # (bsz, F)
            pool_argmax[:bsz] = relu_out.argmax(axis=1)

            # Linear
            logits = pool_out @ fc_w + fc_b                      # (bsz, C)

            # Softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            d_logits = probs / bsz                               # (bsz, C)

            # ---- Backward ----
            # Linear
            d_fc_w = pool_out.T @ d_logits                       # (F, C)
            d_fc_b = d_logits.sum(axis=0)                        # (C,)
            d_pool = d_logits @ fc_w.T                           # (bsz, F)

            # Max pool: scatter gradients to argmax positions
            d_relu = np.zeros_like(relu_out)                     # (bsz, 64, F)
            d_relu[np.arange(bsz)[:,None], pool_argmax[:bsz], np.arange(NUM_FILTERS)] = d_pool

            # ReLU
            d_conv = d_relu * (conv_out > 0)

            # Convolution
            d_conv_flat = d_conv.reshape(-1, NUM_FILTERS)        # (bsz*64, F)
            d_conv_w = d_conv_flat.T @ x_col_flat                # (F, 5)
            d_conv_b = d_conv_flat.sum(axis=0)                   # (F,)
            d_x_col_flat = d_conv_flat @ conv_w                  # (bsz*64, 5)

            # Unfold d_x_col_flat back to padded input gradients
            d_x_col = d_x_col_flat.reshape(bsz, 64, KERNEL_SIZE)
            d_x_pad = np.zeros((bsz, 68), dtype=np.float32)
            for k in range(KERNEL_SIZE):
                d_x_pad[:, k:k+64] += d_x_col[:, :, k]
            # d_x = d_x_pad[:, 2:-2]  # not needed further

            # L2 regularization
            d_conv_w += L2 * conv_w
            d_fc_w += L2 * fc_w

            grads = [d_conv_w, d_conv_b, d_fc_w, d_fc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # ---- Export weights ----
    # Order: conv_w (F,5), conv_b (F), fc_w (F,2), fc_b (2)
    out = struct.pack("<5i", MAGIC, d, NUM_FILTERS, KERNEL_SIZE, C)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * 1D CNN: 8 filters, kernel 5, global max pool, linear 8->2.
 * Input record: 64 bytes. Output: 1 byte class (0 or 1). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x314E4E43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int)hd[1], F = (int)hd[2], K = (int)hd[3], C = (int)hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    long expected = 20 + 4L * (F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *fc_w = p; p += F * C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float x_pad[68];
    float max_val[8];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize to [-1,1] and pad
        for (int j = 0; j < 2; j++) x_pad[j] = 0.0f;
        for (int j = 0; j < d; j++) x_pad[2 + j] = (xi[j] - 127.5f) / 127.5f;
        for (int j = 0; j < 2; j++) x_pad[2 + d + j] = 0.0f;

        // Convolution + ReLU + global max pool
        for (int f = 0; f < F; f++) {
            max_val[f] = -INFINITY;
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += x_pad[t + kk] * conv_w[f * K + kk];
                }
                if (sum > 0.0f && sum > max_val[f]) max_val[f] = sum;
            }
        }

        // Linear layer
        float scores[2] = {fc_b[0], fc_b[1]};
        for (int f = 0; f < F; f++) {
            scores[0] += max_val[f] * fc_w[f * C + 0];
            scores[1] += max_val[f] * fc_w[f * C + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```