```hypothesis
Family: label-cnn1d (1D CNN with global max pooling). The anomalies are local temporal patterns (spike, level shift, frequency change) that a small 1D convolution can detect translation-invariantly. Global max pooling then selects the most anomalous response across the 64-sample window. This should beat the per-position linear model on accuracy while keeping inference cost very low (a few thousand FLOPs per item). If dev accuracy does not exceed label-linear, or if inference instructions per item exceed ~2x label-linear, the approach fails.
```
```python
"""1D CNN with global max pooling for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1D(16 filters, kernel 5, ReLU) -> GlobalMaxPool -> Dense(2).
Weights format: magic 0x314E4E43, d, C, F, K; float32 mean[d], std[d], conv_w[F][K], conv_b[F], dense_w[F][C], dense_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
EPOCHS = 50
BATCH = 64
FILTERS = 16
KERNEL = 5
L2 = 1e-5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    n = X_bytes.shape[0]
    rng = np.random.default_rng(SEED)

    # Per-position normalization
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std

    # Initialize weights
    # Conv: [F, K]
    conv_w = (rng.normal(0, math.sqrt(2.0 / KERNEL), (FILTERS, KERNEL))).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    # Dense: [F, C]
    dense_w = (rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, C))).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    # Adam state
    params = [conv_w, conv_b, dense_w, dense_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(x_batch):
        # x_batch: [B, d]
        B = x_batch.shape[0]
        # Conv1D with padding='same' (zero padding)
        half = KERNEL // 2
        pad = np.pad(x_batch, ((0,0), (half, half)), mode='constant')
        conv_out = np.zeros((B, d, FILTERS), np.float32)
        for f in range(FILTERS):
            for k in range(KERNEL):
                conv_out[:, :, f] += pad[:, k:k+d] * conv_w[f, k]
            conv_out[:, :, f] += conv_b[f]
        relu = np.maximum(conv_out, 0)
        # Global max pool over time
        pooled = relu.max(axis=1)  # [B, F]
        # Dense
        logits = pooled @ dense_w + dense_b  # [B, C]
        return logits, pooled, relu

    def loss_grad(logits, y_batch):
        # cross entropy gradient
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        return probs / B  # dL/dlogits

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, pooled, relu = forward(xb)
            grad_logits = loss_grad(logits, yb)  # [B, C]
            # Dense grad
            grad_dense_w = pooled.T @ grad_logits  # [F, C]
            grad_dense_b = grad_logits.sum(axis=0)  # [C]
            # Backprop to pooled
            grad_pooled = grad_logits @ dense_w.T  # [B, F]
            # Backprop through max pool: only the max positions get gradient
            grad_relu = np.zeros_like(relu)
            for f in range(FILTERS):
                max_pos = relu[:, :, f].argmax(axis=1)
                grad_relu[np.arange(len(idx)), max_pos, f] = grad_pooled[:, f]
            # Backprop through ReLU
            grad_relu[relu <= 0] = 0
            # Backprop to conv_w, conv_b, and input (not needed)
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            half = KERNEL // 2
            pad = np.pad(xb, ((0,0), (half, half)), mode='constant')
            for f in range(FILTERS):
                grad_conv_b[f] = grad_relu[:, :, f].sum()
                for k in range(KERNEL):
                    grad_conv_w[f, k] = (grad_relu[:, :, f] * pad[:, k:k+d]).sum()
            # Add L2
            grad_conv_w += L2 * conv_w
            grad_dense_w += L2 * dense_w
            grads = [grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Serialize weights
    magic = 0x314E4E43  # 'CNN1' little-endian
    header = struct.pack("<5i", magic, d, C, FILTERS, KERNEL)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        dense_w.astype("<f4").tobytes() +
        dense_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* 1D CNN inference for label-cnn1d: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x314E4E43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 16 || K != 5) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    long expected = 20L + 4L * (d + d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);
    int half = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];
        // Conv1D with zero padding
        for (int f = 0; f < F; f++) {
            float bias = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - half;
                    float val = (idx >= 0 && idx < d) ? norm[idx] : 0.0f;
                    sum += val * conv_w[(long)f * K + kk];
                }
                conv_out[(long)t * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }
        // Global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f]; // t=0
            for (int t = 1; t < d; t++) {
                float v = conv_out[(long)t * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }
        // Dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * dense_w[(long)f * C + c];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```