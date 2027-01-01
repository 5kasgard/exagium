```hypothesis
Family: label-conv1d – a tiny 1D CNN with per-position normalization, 8 filters of width 5, ReLU, global max-pooling, and a linear head.  
Why: The anomalies (spikes, level shifts, frequency changes) are local or spectral patterns that convolution + max-pooling captures better than per-position linear features, while staying extremely cheap (≈2k instructions/item).  
Failure signal: Dev accuracy ≤ 0.9695 (label-linear’s score) or inference cost > 10k instructions/item.
```

```python
"""label-conv1d: 1D conv (K=8, F=5) + ReLU + global max-pool + linear.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed, no tuning split used)
K = 8          # number of filters
F = 5          # filter width (odd, valid convolution)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000  # same as label-linear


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
    C = card["classes"]
    d = X.shape[1]
    assert d == 64 and C == 2 and F <= d

    rng = np.random.default_rng(SEED)

    # Per-position normalization (z-score) on full training set
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = ((X.astype(np.float32) - mean) / std)  # (N, d)

    # Parameters
    # Conv: weight (K, F), bias (K)
    W_conv = (rng.uniform(-1, 1, (K, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    # Linear: weight (K, C), bias (C)
    W_lin = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    N = X_norm.shape[0]
    steps_per_epoch = (N + BATCH - 1) // BATCH
    total_steps = min(MAX_EPOCHS, math.ceil(SAMPLES / N)) * steps_per_epoch
    t = 0

    # Precompute valid convolution indices
    T_valid = d - F + 1  # 60

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / N))):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]           # (B, d)
            yy = y[idx]               # (B,)
            B = x.shape[0]

            # Forward
            # Conv: (B, K, T_valid)
            conv_out = np.zeros((B, K, T_valid), np.float32)
            for k in range(K):
                for i in range(F):
                    conv_out[:, k, :] += x[:, i:i+T_valid] * W_conv[k, i]
            conv_out += b_conv.reshape(1, K, 1)
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global max-pool over time
            pool_out = relu_out.max(axis=2)          # (B, K)
            # Linear
            logits = pool_out @ W_lin + b_lin        # (B, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B                  # (B, C)

            # Backprop linear
            grad_W_lin = pool_out.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_lin.T        # (B, K)

            # Backprop max-pool (route gradient to max positions)
            grad_relu = np.zeros_like(relu_out)
            for b in range(B):
                for k in range(K):
                    t_max = np.argmax(relu_out[b, k])
                    grad_relu[b, k, t_max] = grad_pool[b, k]

            # Backprop ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backprop conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = grad_conv.sum(axis=(0, 2))
            for k in range(K):
                for i in range(F):
                    grad_W_conv[k, i] = (x[:, i:i+T_valid] * grad_conv[:, k, :]).sum(axis=0).sum()
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights.bin
    # Header: magic, d, K, F, C
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, d, K, F, C)
    # Floats: mean[d], std[d], W_conv[K*F], b_conv[K], W_lin[K*C], b_lin[C]
    floats = []
    floats.append(mean)
    floats.append(std)
    floats.append(W_conv.ravel())
    floats.append(b_conv)
    floats.append(W_lin.ravel())
    floats.append(b_lin)
    body = b"".join(arr.astype("<f4").tobytes() for arr in floats)
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int T_valid = d - F + 1;
    size_t expected = 20 + 4L*(d + d + K*F + K + K*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + K*F;
    const float *W_lin = b_conv + K;
    const float *b_lin = W_lin + K*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(K * T_valid * sizeof(float));
    float *pool_out = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv + ReLU + max-pool
        for (int f = 0; f < K; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < T_valid; t++) {
                float sum = b_conv[f];
                for (int u = 0; u < F; u++) {
                    sum += x_norm[t+u] * W_conv[f*F + u];
                }
                if (sum > maxv) maxv = sum;
            }
            pool_out[f] = maxv > 0 ? maxv : 0.0f;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < K; f++) {
                sum += pool_out[f] * W_lin[f*C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```