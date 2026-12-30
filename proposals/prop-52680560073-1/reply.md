```hypothesis
Family: label-cnn1d (1D convolution + max pooling + linear).  
Why: The anomalies (spike, level shift, frequency change) are local or global temporal patterns. A small 1D CNN with ReLU and max pooling can detect a spike anywhere in the 64-sample window, while a linear model only sees a weighted sum. The model has ~130 parameters, so it trains fast and infers with ~5k multiply-adds per record.  
Failure sign: If dev accuracy does not exceed label-linear, the anomalies may be too subtle for the fixed kernel size or the model overfits the tiny training set.
```

```python
"""label-cnn1d: 1D CNN with max pooling for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1234), single thread, numpy only.
Architecture: input 64 -> per-position standardization -> conv1d(16 filters, kernel 5, bias) -> ReLU -> global max pool -> linear(2) -> logits.
Exported weights: magic 0x434E4E31, d, C_out, K, C; float32 mean[d], std[d], conv_w[C_out*K], conv_b[C_out], fc_w[C*C_out], fc_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
SEED = 1234
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
C_OUT = 16
KERNEL = 5
VALIDATION_SPLIT = 0.2  # last 20% for tuning (not used in final training)

rng = np.random.default_rng(SEED)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sliding_window_view(x, window):
    """x: (B, 1, L) -> (B, L-window+1, window)"""
    B, _, L = x.shape
    out = np.lib.stride_tricks.sliding_window_view(x, window, axis=2)  # (B,1, L-w+1, window)
    return out.reshape(B, L - window + 1, window)

def softmax_cross_entropy_grad(logits, y):
    """logits: (B, C), y: (B,) -> gradient wrt logits (B, C)"""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]  # 64

    # Per-position standardization on full training set (we'll use these for inference)
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std
    X = X[:, None, :]  # (N, 1, d)

    # Split for validation (last 20%) to tune hyperparameters (here we just hardcode, but we keep the split)
    n = X.shape[0]
    val_size = int(n * VALIDATION_SPLIT)
    train_size = n - val_size
    # We'll train on all data for final weights, but we could use validation to pick hyperparams.
    # For final submission we train on all data.

    # Initialize weights
    # conv: (C_out, K)
    conv_w = (rng.normal(0, math.sqrt(2.0 / KERNEL), (C_OUT, KERNEL))).astype(np.float32)
    conv_b = np.zeros(C_OUT, np.float32)
    # fc: (C, C_out)
    fc_w = (rng.normal(0, math.sqrt(2.0 / C_OUT), (C, C_OUT))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]          # (B, 1, d)
            yy = y[idx]         # (B,)

            # Forward
            windows = sliding_window_view(x, KERNEL)  # (B, L-K+1, K)
            # conv: (B, L-K+1, C_out)
            conv_out = np.einsum('btk,ck->btc', windows, conv_w) + conv_b
            relu_out = np.maximum(conv_out, 0)
            # max pooling over time
            pool_out = relu_out.max(axis=1)  # (B, C_out)
            # fc
            logits = pool_out @ fc_w.T + fc_b  # (B, C)

            # Loss gradient
            dlogits = softmax_cross_entropy_grad(logits, yy)  # (B, C)

            # Backward
            # fc gradients
            dfc_w = dlogits.T @ pool_out + L2 * fc_w  # (C, C_out)
            dfc_b = dlogits.sum(axis=0)
            dpool = dlogits @ fc_w  # (B, C_out)

            # max pooling gradient: route to argmax positions
            argmax = relu_out.argmax(axis=1)  # (B, C_out)
            drelu = np.zeros_like(relu_out)
            for b in range(len(idx)):
                for c in range(C_OUT):
                    drelu[b, argmax[b, c], c] = dpool[b, c]

            # ReLU gradient
            drelu[conv_out <= 0] = 0

            # conv gradients
            # dconv_w = sum_b sum_t drelu[b,t,c] * windows[b,t,:]
            dconv_w = np.einsum('btc,btk->ck', drelu, windows) + L2 * conv_w
            dconv_b = drelu.sum(axis=(0,1))

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # After training on all data, export weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, C_OUT, KERNEL, C)
    blob = header
    blob += mean.astype("<f4").tobytes()
    blob += std.astype("<f4").tobytes()
    blob += conv_w.astype("<f4").tobytes()
    blob += conv_b.astype("<f4").tobytes()
    blob += fc_w.astype("<f4").tobytes()
    blob += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C_out = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C_out != 16 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + (size_t)d*4*2 + (size_t)C_out*K*4 + (size_t)C_out*4 + (size_t)C*C_out*4 + (size_t)C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + C_out * K;
    const float *fc_w = conv_b + C_out;
    const float *fc_b = fc_w + C * C_out;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_buf[64];
    float conv_out[60];  // max 60 positions
    float pool_out[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) {
            in_buf[j] = (xi[j] - mean[j]) / std[j];
        }
        // convolution + ReLU + max pooling per filter
        for (int f = 0; f < C_out; f++) {
            float max_val = -1e30f;
            for (int t = 0; t <= d - K; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += in_buf[t + kk] * conv_w[f * K + kk];
                }
                float val = sum > 0 ? sum : 0;
                if (val > max_val) max_val = val;
            }
            pool_out[f] = max_val;
        }
        // fully connected
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < C_out; f++) {
                sum += pool_out[f] * fc_w[c * C_out + f];
            }
            logits[c] = sum;
        }
        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```