```hypothesis
We propose a 1D CNN family (label-cnn1d) with one convolutional layer (16 filters, kernel 5), global average pooling, and a linear classifier. This should capture local temporal patterns (spikes, level shifts, frequency changes) better than a linear model on raw bytes, while remaining very small and fast at inference. If dev accuracy does not exceed label-linear by at least 0.5%, the family does not justify its complexity.
```
```python
"""label-cnn1d: 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (64,) -> normalize -> Conv1D(16 filters, kernel=5, padding=2) -> ReLU -> GlobalAvgPool -> Linear(2) -> logits.
Training: Adam, LR=1e-3, L2=1e-4, batch=64, epochs=50, seed=1. Deterministic, single thread.
Weights format: magic=0x434E4E31, int32 d=64, F=16, K=5, C=2; then float32 arrays: conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 50
F, K, C = 16, 5, 2  # filters, kernel size, classes
PAD = K // 2
MAGIC = 0x434E4E31  # "CNN1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kernel, pad):  # x: (N, L), kernel=K, pad=PAD -> (N, L, K)
    N, L = x.shape
    xp = np.pad(x, ((0,0),(pad,pad)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(xp, kernel, axis=1)  # (N, L, K)
    return cols  # (N, L, K)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # Normalize to [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5  # (n, 64)

    rng = np.random.default_rng(SEED)
    # Initialize weights
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]  # (B, 64)
            yy = y[idx]
            B = x.shape[0]
            # Forward
            col = im2col(x, K, PAD)  # (B, 64, 5)
            conv_out = np.einsum('blk,fk->blf', col, conv_w) + conv_b  # (B, 64, F)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=1)  # (B, F)
            logits = pool_out @ fc_w + fc_b  # (B, C)
            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, C)
            # Backprop
            grad_fc_w = pool_out.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ fc_w.T  # (B, F)
            grad_relu = grad_pool[:, None, :] / 64.0  # (B, 1, F)
            grad_relu = grad_relu * (conv_out > 0)  # (B, 64, F)
            grad_conv_w = np.einsum('blk,blf->fk', col, grad_relu) + L2 * conv_w
            grad_conv_b = grad_relu.sum(axis=(0,1))
            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = struct.pack("<5i", MAGIC, d, F, K, C)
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
 * Input record: 64 bytes. Output: one byte class (0 or 1).
 * Weights format: magic(0x434E4E31), int32 d=64, F=16, K=5, C=2;
 * float32 conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *fc_w = p; p += F * C;
    const float *fc_b = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *col = malloc(sizeof(float) * d * K);   // im2col buffer for one sample (64*5)
    float *conv_out = malloc(sizeof(float) * d * F); // (64, F)
    float *pool_out = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize to [-1,1]
        float in[64];
        for (int j = 0; j < d; j++) in[j] = (xi[j] - 127.5f) / 127.5f;
        // im2col with padding=2
        for (int j = 0; j < d; j++) {
            for (int kk = 0; kk < K; kk++) {
                int idx = j + kk - 2; // K=5, pad=2
                float val = (idx >= 0 && idx < d) ? in[idx] : 0.0f;
                col[j * K + kk] = val;
            }
        }
        // Conv1D: (d, K) x (K, F) -> (d, F)
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += col[j * K + kk] * conv_w[f * K + kk];
                }
                conv_out[j * F + f] = sum;
            }
        }
        // ReLU and global average pool
        for (int f = 0; f < F; f++) pool_out[f] = 0.0f;
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < F; f++) {
                float v = conv_out[j * F + f];
                if (v > 0.0f) pool_out[f] += v;
            }
        }
        for (int f = 0; f < F; f++) pool_out[f] /= d;
        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * fc_w[f * C + c];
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