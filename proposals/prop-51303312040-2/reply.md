```hypothesis
We propose a 1D CNN family (label-cnn1d) that exploits local temporal patterns in the 64-sample windows. Anomalies (spikes, level shifts, frequency changes) manifest as local deviations in the time series, which a small convolutional layer with ReLU and global max pooling can detect efficiently. The model uses per-position z-score normalization (like label-linear) followed by 8 filters of kernel size 3, adding only ~178 float32 parameters. It should surpass label-linear accuracy because it captures non-linear local interactions, while inference cost remains low (a few hundred FLOPs per item). If dev accuracy does not improve over label-linear, the hypothesis fails.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(K=8, L=3, ReLU) -> GlobalMaxPool -> Linear(2).
Deterministic (seed 1), single thread, Adam lr=1e-3, batch=64, epochs=50."""
import json, math, struct, sys
from numpy.lib.stride_tricks import sliding_window_view

import numpy as np

SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 50
K = 8          # number of filters
L = 3          # kernel size
C = 2          # classes (fixed by task)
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
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # per-position z-score normalization (float64 for stats)
    mean = X.mean(axis=0, dtype=np.float64)
    std  = X.std(axis=0, dtype=np.float64)
    std[std == 0] = 1.0
    X_norm = ((X.astype(np.float64) - mean) / std).astype(np.float32)  # (n, d)

    # Initialize parameters (float32)
    # Conv: He init for ReLU
    W_conv = (rng.normal(0, math.sqrt(2.0 / L), size=(K, L)).astype(np.float32))
    b_conv = np.zeros(K, dtype=np.float32)
    # Linear: Xavier init
    W_lin = (rng.normal(0, math.sqrt(1.0 / K), size=(C, K)).astype(np.float32))
    b_lin = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    T = d - L + 1  # conv output length

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]          # (B, d)
            yy = y[idx]              # (B,)
            B = x.shape[0]

            # --- Forward ---
            # sliding windows: (B, T, L)
            windows = sliding_window_view(x, window_shape=L, axis=1)
            # flatten to (B*T, L)
            windows_flat = windows.reshape(-1, L)
            # conv: (B*T, K)
            conv_flat = windows_flat @ W_conv.T + b_conv
            conv_out = conv_flat.reshape(B, T, K)
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global max pool over time: (B, K)
            pool_out = np.max(relu_out, axis=1)
            # Linear: (B, C)
            scores = pool_out @ W_lin.T + b_lin

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_scores = probs / B  # (B, C)

            # --- Backward ---
            # Linear grads
            grad_W_lin = grad_scores.T @ pool_out          # (C, K)
            grad_b_lin = grad_scores.sum(axis=0)           # (C,)
            grad_pool = grad_scores @ W_lin                # (B, K)

            # Max pool grad: route gradient to max positions
            # Find argmax per filter per sample
            max_pos = np.argmax(relu_out, axis=1)          # (B, K)
            grad_relu = np.zeros_like(relu_out)
            for b in range(B):
                for k in range(K):
                    grad_relu[b, max_pos[b, k], k] = grad_pool[b, k]

            # ReLU grad
            grad_conv = grad_relu * (conv_out > 0)

            # Conv grads
            grad_conv_flat = grad_conv.reshape(-1, K)      # (B*T, K)
            grad_W_conv = grad_conv_flat.T @ windows_flat  # (K, L)
            grad_b_conv = grad_conv_flat.sum(axis=0)       # (K,)

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # --- Save weights ---
    # Format: magic, d, K, L, C (int32 each)
    # then mean[d], std[d] (float32)
    # then W_conv[K*L], b_conv[K], W_lin[C*K], b_lin[C] (float32)
    header = struct.pack("<5i", MAGIC, d, K, L, C)
    mean32 = mean.astype(np.float32)
    std32  = std.astype(np.float32)
    body = (
        mean32.tobytes() + std32.tobytes() +
        W_conv.astype(np.float32).tobytes() + b_conv.astype(np.float32).tobytes() +
        W_lin.astype(np.float32).tobytes() + b_lin.astype(np.float32).tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic(0x314E4E43), d, K, L, C (int32),
 *   mean[d], std[d], W_conv[K*L], b_conv[K], W_lin[C*K], b_lin[C] (float32). */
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
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (d != 64 || K <= 0 || L <= 0 || C != 2) { fprintf(stderr, "bad header dims\n"); return 3; }
    int T = d - L + 1;
    long expected_floats = 2L*d + (long)K*L + K + (long)C*K + C;
    long expected_bytes = 20 + 4 * expected_floats;
    if (nw != expected_bytes) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected_bytes); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)K * L;
    const float *W_lin = b_conv + K;
    const float *b_lin = W_lin + (long)C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_f = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * T * K);
    float *pool_out = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            in_f[j] = (xi[j] - mean[j]) / std[j];
        }

        // convolution + ReLU
        for (int f = 0; f < K; f++) {
            const float *wf = W_conv + f * L;
            float bf = b_conv[f];
            for (int t = 0; t < T; t++) {
                float sum = bf;
                for (int l = 0; l < L; l++) {
                    sum += in_f[t + l] * wf[l];
                }
                conv_out[f * T + t] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global max pool
        for (int f = 0; f < K; f++) {
            float mx = conv_out[f * T];
            for (int t = 1; t < T; t++) {
                float v = conv_out[f * T + t];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            const float *wc = W_lin + c * K;
            for (int f = 0; f < K; f++) {
                sum += pool_out[f] * wc[f];
            }
            scores[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```