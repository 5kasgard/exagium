```hypothesis
Family: label-cnn1d (1D convolution + global average pooling + linear).
Why: The data are 64-sample quantized sinusoids; anomalies (spikes, level shifts, frequency changes) are local or spectral patterns that a small 1D CNN can capture better than a per-position linear model. The model uses per-position z-scoring, 8 filters of kernel 5, ReLU, global average pooling, and a 2-class linear head. It has ~194 float32 weights (776 bytes) and ~3k multiply-adds per item, far cheaper than an MLP.
Failure signal: If dev accuracy does not exceed label-linear (which uses 64*2=128 weights) by at least 0.5%, the extra non-linearity is not justified.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(8 filters, kernel=5, padding=same) -> ReLU ->
GlobalAveragePooling -> Linear(2). Trained with Adam, deterministic seed 1."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
K = 8          # number of filters
L = 5          # kernel size
LR = 1e-3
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
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position z-score on training data
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    inv_sd = 1.0 / sd
    Z = (X.astype(np.float32) - mu) * inv_sd   # (n, d)

    # Initialize weights
    rng = np.random.default_rng(SEED)
    # Conv weights: (K, L), bias: (K,)
    W_conv = (rng.uniform(-1, 1, (K, L)) * math.sqrt(6.0 / L)).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    # FC weights: (K, C), bias: (C,)
    W_fc = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Z_batch):
        # Z_batch: (B, d)
        B = Z_batch.shape[0]
        # Convolution with padding='same' (zero padding)
        pad = L // 2
        Z_pad = np.pad(Z_batch, ((0,0), (pad, pad)), mode='constant')  # (B, d+2*pad)
        # im2col
        cols = np.lib.stride_tricks.sliding_window_view(Z_pad, L, axis=1)  # (B, d, L)
        # (B, d, L) @ (L, K) -> (B, d, K)
        conv_out = np.einsum('bdl,lk->bdk', cols, W_conv.T) + b_conv  # (B, d, K)
        relu_out = np.maximum(conv_out, 0)
        # Global average pooling over time (axis=1)
        pooled = relu_out.mean(axis=1)  # (B, K)
        # Linear
        logits = pooled @ W_fc + b_fc   # (B, C)
        return logits, pooled, relu_out, cols

    def softmax_cross_entropy_grad(logits, y_batch):
        # logits: (B, C), y_batch: (B,)
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        return probs / B  # (B, C)

    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Z_batch = Z[idx]
            y_batch = y[idx]
            logits, pooled, relu_out, cols = forward(Z_batch)
            g_logits = softmax_cross_entropy_grad(logits, y_batch)  # (B, C)

            # Gradients
            # FC
            g_W_fc = pooled.T @ g_logits  # (K, C)
            g_b_fc = g_logits.sum(axis=0)  # (C,)
            g_pooled = g_logits @ W_fc.T   # (B, K)

            # Pooling (average over time)
            g_relu = g_pooled[:, None, :] / d  # (B, 1, K) broadcast to (B, d, K)

            # ReLU
            g_conv = g_relu * (relu_out > 0)  # (B, d, K)

            # Convolution
            # g_W_conv: (L, K) = sum_b sum_t cols[b,t,:] * g_conv[b,t,k]
            g_W_conv = np.einsum('bdl,bdk->lk', cols, g_conv)  # (L, K)
            g_b_conv = g_conv.sum(axis=(0,1))  # (K,)

            grads = [g_W_conv.T.astype(np.float32), g_b_conv.astype(np.float32),
                     g_W_fc.astype(np.float32), g_b_fc.astype(np.float32)]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, K, L, C, mu[d], inv_sd[d], W_conv[K][L], b_conv[K], W_fc[K][C], b_fc[C]
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, K, L, C)
    out += mu.astype("<f4").tobytes()
    out += inv_sd.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: 1 byte class (0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d, K, L, C
 *   float32 mu[d], inv_sd[d]
 *   float32 W_conv[K][L], b_conv[K]
 *   float32 W_fc[K][C], b_fc[C]
 */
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
    int32_t *hdr = (int32_t *)wb;
    if (nw < 20 || hdr[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdr[1], K = hdr[2], L = hdr[3], C = hdr[4];
    if (d != 64 || K != 8 || L != 5 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    size_t expected = 20 + (size_t)d*4*2 + (size_t)K*L*4 + (size_t)K*4 + (size_t)K*C*4 + (size_t)C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mu = (const float *)(hdr + 5);
    const float *inv_sd = mu + d;
    const float *W_conv = inv_sd + d;
    const float *b_conv = W_conv + (size_t)K * L;
    const float *W_fc = b_conv + K;
    const float *b_fc = W_fc + (size_t)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *znorm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * K * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    int pad = L / 2;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) znorm[j] = (xi[j] - mu[j]) * inv_sd[j];

        // Convolution (padding='same' with zeros)
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < K; f++) {
                float acc = b_conv[f];
                for (int l = 0; l < L; l++) {
                    int idx = t + l - pad;
                    float val = (idx >= 0 && idx < d) ? znorm[idx] : 0.0f;
                    acc += val * W_conv[f * L + l];
                }
                conv_out[t * K + f] = acc > 0 ? acc : 0; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < K; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[t * K + f];
            pooled[f] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float acc = b_fc[c];
            for (int f = 0; f < K; f++) acc += pooled[f] * W_fc[f * C + c];
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```