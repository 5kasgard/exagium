```hypothesis
A tiny 1D CNN (16 filters, kernel 3, ReLU, global average pooling, linear head) exploits local temporal patterns
(spikes, level shifts, frequency changes) that a linear model misses. With ~100 parameters it stays ultra-fast.
If dev accuracy does not beat label-linear by ≥1 pp, the extra complexity is not warranted.
```
```python
"""1D CNN family for fixed-size byte sequences: 16 filters, kernel 3, ReLU, global avg pool, linear.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weight format (little-endian):
  uint32 magic=0x434E4E31, d, F, K, C
  float32 mean[d], std[d]
  float32 conv_w[F][K], conv_b[F]
  float32 lin_w[F][C], lin_b[C]
"""
import json, math, struct, sys

import numpy as np

# Fixed architecture hyperparameters
F = 16          # number of filters
K = 3           # kernel size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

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
    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position normalization (ordinal features)
    rng = np.random.default_rng(SEED)
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std               # (n, d)

    # Initialize weights (Glorot uniform)
    # Conv: (F, K)
    limit = math.sqrt(6.0 / (1 * K))
    conv_w = rng.uniform(-limit, limit, (F, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # Linear: (F, C)
    limit = math.sqrt(6.0 / F)
    lin_w = rng.uniform(-limit, limit, (F, C)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Training loop
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]                  # (b, d)
            yy = y[idx]
            b = x.shape[0]

            # Forward
            # Conv1D same padding (output length d)
            # We'll compute via im2col for simplicity (small sizes)
            # im2col: (b, d, K) -> each position j takes x[:, j:j+K] with padding
            pad = K // 2
            x_pad = np.pad(x, ((0,0),(pad,pad)), mode='constant')   # (b, d+2*pad)
            col = np.lib.stride_tricks.sliding_window_view(x_pad, K, axis=1)  # (b, d, K)
            # conv_out[b, j, f] = sum_k col[b, j, k] * conv_w[f, k] + conv_b[f]
            conv_out = np.einsum('bjk,fk->bjf', col, conv_w) + conv_b   # (b, d, F)
            relu_out = np.maximum(conv_out, 0)
            # Global average pooling over time
            pool_out = relu_out.mean(axis=1)                            # (b, F)
            # Linear
            logits = pool_out @ lin_w + lin_b                           # (b, C)

            # Softmax cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b                                     # (b, C)

            # Backward linear
            grad_lin_w = pool_out.T @ grad_logits + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ lin_w.T                           # (b, F)

            # Backward pooling (average)
            grad_relu = grad_pool[:, None, :] / d                       # (b, 1, F) broadcast to (b, d, F)

            # Backward ReLU
            grad_relu[conv_out <= 0] = 0

            # Backward conv
            # grad_conv_w[f, k] = sum_{b,j} grad_relu[b, j, f] * col[b, j, k]
            grad_conv_w = np.einsum('bjf,bjk->fk', grad_relu, col) + L2 * conv_w
            grad_conv_b = grad_relu.sum(axis=(0,1))

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, F, K, C
    header = struct.pack("<5I", 0x434E4E31, d, F, K, C)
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
/* 1D CNN inference: ./infer weights.bin in.rec N
 * Each input record: d bytes (64). Output: 1 byte class (0/1). */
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
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 3 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    float *fp = (float *)(hd + 5);
    float *mean = fp; fp += d;
    float *std  = fp; fp += d;
    float *conv_w = fp; fp += F * K;
    float *conv_b = fp; fp += F;
    float *lin_w  = fp; fp += F * C;
    float *lin_b  = fp; fp += C;
    size_t expected = 20 + (size_t)(d + d + F*K + F + F*C + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];
        // Conv1D same padding (K=3, pad=1)
        int pad = K / 2;
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    float val = (idx >= 0 && idx < d) ? xn[idx] : 0.0f;
                    sum += val * conv_w[f * K + kk];
                }
                conv_out[j * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }
        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += conv_out[j * F + f];
            pool_out[f] = sum / d;
        }
        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * lin_w[f * C + c];
            logits[c] = sum;
        }
        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```