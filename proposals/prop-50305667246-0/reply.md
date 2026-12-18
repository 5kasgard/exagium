```hypothesis
Family: label-conv1d. A tiny 1D convolution (8 filters, kernel 5) with ReLU and global average pooling captures local temporal anomalies (spikes, frequency shifts) that per-byte linear models miss. The model has ~500 parameters, trains in seconds, and runs at ~2 µs/item. If dev accuracy does not exceed label-linear by >1%, the convolution adds no value for this task.
```
```python
"""label-conv1d: 1D conv + ReLU + global avg pool + linear for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen a priori for 64-sample windows)
SEED = 1
K = 8          # number of filters
L = 5          # kernel size (odd)
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MAGIC = 0x434F4E56  # 'CONV'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, L):
    """x: (B, d) -> (B*d, L) with zero padding same."""
    pad = L // 2
    x_pad = np.pad(x, ((0, 0), (pad, pad)), mode='constant')
    # sliding windows of length L along axis=1
    cols = np.lib.stride_tricks.sliding_window_view(x_pad, L, axis=1)  # (B, d, L)
    return cols.reshape(-1, L)

def softmax_cross_entropy_grad(logits, y):
    """logits: (B, C), y: (B,) -> gradient dL/dlogits (B, C)"""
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
    d = X_bytes.shape[1]
    n = X_bytes.shape[0]

    # Normalize bytes to [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5

    rng = np.random.default_rng(SEED)

    # He init for conv (ReLU), Xavier for linear
    W_conv = (rng.normal(0, math.sqrt(2.0 / L), size=(K, L))).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    W_lin = (rng.normal(0, math.sqrt(2.0 / K), size=(K, C))).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = xb.shape[0]

            # Forward
            cols = im2col(xb, L)                 # (B*d, L)
            z = cols @ W_conv.T + b_conv         # (B*d, K)
            h = np.maximum(z, 0)                 # ReLU
            p = h.reshape(B, d, K).mean(axis=1)  # (B, K) global avg pool
            logits = p @ W_lin + b_lin           # (B, C)

            # Loss gradient
            grad_logits = softmax_cross_entropy_grad(logits, yb)  # (B, C)

            # Backward linear
            grad_W_lin = p.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_p = grad_logits @ W_lin.T                          # (B, K)

            # Backward pool + ReLU
            grad_h = grad_p[:, None, :] / d                         # (B, 1, K)
            grad_z = grad_h * (z.reshape(B, d, K) > 0)              # (B, d, K)
            grad_z_flat = grad_z.reshape(-1, K)                     # (B*d, K)

            # Backward conv
            grad_W_conv = grad_z_flat.T @ cols + L2 * W_conv        # (K, L)
            grad_b_conv = grad_z_flat.sum(axis=0)                   # (K,)

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, K, L, C; then float32 arrays in order
    header = struct.pack("<5i", MAGIC, d, K, L, C)
    body = (
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_lin.astype("<f4").tobytes() +
        b_lin.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (quantized samples). Output: one byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 20L + 4L * ((long)K * L + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + (long)K * L;
    const float *W_lin  = b_conv + K;
    const float *b_lin  = W_lin + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * K * d);  // reuse buffer for each record
    float *pool     = malloc(sizeof(float) * K);
    float *scores   = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize to [-1,1] and compute conv + ReLU
        int pad = L / 2;
        for (int f = 0; f < K; f++) {
            const float *wf = W_conv + (long)f * L;
            float bf = b_conv[f];
            float sum_pool = 0.0f;
            for (int t = 0; t < d; t++) {
                float acc = bf;
                for (int j = 0; j < L; j++) {
                    int idx = t - pad + j;
                    if (idx >= 0 && idx < d) {
                        float val = (xi[idx] - 127.5f) / 127.5f;
                        acc += val * wf[j];
                    }
                }
                float h = acc > 0.0f ? acc : 0.0f;
                sum_pool += h;
            }
            pool[f] = sum_pool / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sc = b_lin[c];
            for (int f = 0; f < K; f++) sc += pool[f] * W_lin[(long)f * C + c];
            scores[c] = sc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```