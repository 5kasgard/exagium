```hypothesis
Family: label-conv1d (1D convolution + global average pooling + linear).
Why: The 64-sample windows are time-series; anomalies (spike, level shift, frequency change) create local or global temporal patterns that a linear per-byte model cannot capture. A small 1D convolution (8 filters, kernel 3) with ReLU and global averaging learns shift-invariant detectors, then a linear head classifies. Parameter count ~180 floats, inference ~1500 multiply-adds per item.
Failure signal: Dev accuracy not above ~0.92 (linear baseline expected ~0.90) or inference cost >2× label-linear.
```

```python
"""label-conv1d: 1D convolutional network for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score normalization -> Conv1d(K=8, F=3, padding=1) -> ReLU
-> GlobalAveragePool -> Linear(C=2). Trained with Adam (lr=3e-3, L2=1e-4), deterministic."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
K = 8          # number of filters
F = 3          # filter size (odd)
PADDING = 1    # (F-1)//2
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Per-position normalization (using training data)
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std           # (n, d)

    # Model parameters
    rng = np.random.default_rng(SEED)
    # Conv weights: (K, F)
    W_conv = (rng.normal(0, math.sqrt(2.0 / F), (K, F)).astype(np.float32))
    b_conv = np.zeros(K, np.float32)
    # Linear weights: (K, C)
    W_lin = (rng.normal(0, math.sqrt(2.0 / K), (K, C)).astype(np.float32))
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute padded indices for convolution (valid convolution with padding=1)
    # For each output position i in 0..d-1, we need input indices i-1, i, i+1 (clamped to 0..d-1)
    pad_idx = np.clip(np.arange(d)[:, None] + np.arange(-PADDING, PADDING+1), 0, d-1)  # (d, F)

    def forward(Xb):  # Xb: (batch, d)
        # Conv
        # Xb_padded: (batch, d, F) via advanced indexing
        Xb_pad = Xb[:, pad_idx]                 # (batch, d, F)
        # Conv: for each filter k, sum over f: Xb_pad[:,:,f] * W_conv[k,f] + b_conv[k]
        # Result: (batch, d, K)
        conv_out = np.einsum('bdf,kf->bdk', Xb_pad, W_conv) + b_conv  # (batch, d, K)
        # ReLU
        h = np.maximum(conv_out, 0)
        # Global average pooling over time (axis=1)
        pooled = h.mean(axis=1)                 # (batch, K)
        # Linear
        logits = pooled @ W_lin + b_lin         # (batch, C)
        return logits, h, pooled

    def softmax_cross_entropy_grad(logits, yb):
        # logits: (batch, C), yb: (batch,)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yb)), yb] -= 1.0
        return probs / len(yb)                  # (batch, C)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb = X_norm[idx]
            yb = y[idx]
            logits, h, pooled = forward(Xb)
            g_logits = softmax_cross_entropy_grad(logits, yb)  # (batch, C)

            # Gradients for linear layer
            g_W_lin = pooled.T @ g_logits + L2 * W_lin          # (K, C)
            g_b_lin = g_logits.sum(axis=0)                      # (C,)

            # Gradient through pooling (average over d)
            g_pooled = g_logits @ W_lin.T                       # (batch, K)
            g_h = g_pooled[:, None, :] / d                      # (batch, 1, K) -> broadcast to (batch, d, K)

            # ReLU gradient
            g_h *= (h > 0)

            # Conv gradients
            # g_h shape (batch, d, K), Xb_pad shape (batch, d, F)
            Xb_pad = Xb[:, pad_idx]                             # (batch, d, F)
            g_W_conv = np.einsum('bdf,bdk->kf', Xb_pad, g_h) + L2 * W_conv  # (K, F)
            g_b_conv = g_h.sum(axis=(0,1))                      # (K,)

            grads = [g_W_conv, g_b_conv, g_W_lin, g_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    # Magic: 0x434F4E56 ("CONV")
    # int32: d, F, K, C
    # float32: mean[d], std[d]
    # float32: W_conv[K][F] (row-major), b_conv[K]
    # float32: W_lin[K][C] (row-major), b_lin[C]
    magic = 0x434F4E56
    header = struct.pack("<5i", magic, d, F, K, C)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_lin.astype("<f4").tobytes() +
            b_lin.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1).
 * Weights format: magic(0x434F4E56), d, F, K, C (int32),
 *   mean[d], std[d], W_conv[K][F], b_conv[K], W_lin[K][C], b_lin[C] (all float32). */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 3 || K != 8 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    int PADDING = 1;

    long expected = 20L + 4L * (2L*d + (long)K*F + K + (long)K*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)K * F;
    const float *W_lin = b_conv + K;
    const float *b_lin = W_lin + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * K * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution + ReLU
        // For each filter k, each position j
        for (int kk = 0; kk < K; kk++) {
            const float *w = W_conv + kk * F;
            float b = b_conv[kk];
            for (int j = 0; j < d; j++) {
                float sum = b;
                for (int f = 0; f < F; f++) {
                    int idx = j + f - PADDING;
                    if (idx < 0) idx = 0;
                    else if (idx >= d) idx = d - 1;
                    sum += x_norm[idx] * w[f];
                }
                conv_out[j * K + kk] = sum > 0 ? sum : 0;
            }
        }

        // Global average pooling
        for (int kk = 0; kk < K; kk++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += conv_out[j * K + kk];
            pooled[kk] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int kk = 0; kk < K; kk++) sum += pooled[kk] * W_lin[kk * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_norm); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```