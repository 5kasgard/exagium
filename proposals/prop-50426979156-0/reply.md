```hypothesis
The anomaly task involves local temporal patterns (spikes, level shifts, frequency changes) that a 1D convolution can detect better than a per-position linear model. A tiny CNN with global max pooling captures position-invariant local features while staying extremely lightweight (≈2k parameters). If it does not beat label-linear on dev accuracy, it indicates the anomalies are not local or the linear model already captures them sufficiently.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
K = 16            # number of convolution filters
KERNEL = 3        # kernel size
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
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

    # Per-position normalization (ordinal types only)
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std

    # Train/validation split (last 20% for tuning)
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    n_tr = X_tr.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Conv weights: (K, KERNEL, 1) -> (K, KERNEL)
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL), (K, KERNEL)).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    # Linear weights: (K, C)
    W_lin = rng.normal(0, math.sqrt(2.0 / K), (K, C)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: (B, d)
        B = x.shape[0]
        # Convolution with zero padding (same length)
        pad = KERNEL // 2
        x_pad = np.pad(x, ((0,0), (pad, pad)), mode='constant')  # (B, d+2*pad)
        conv_out = np.zeros((B, d, K), np.float32)
        for k in range(K):
            for i in range(KERNEL):
                conv_out[:, :, k] += x_pad[:, i:i+d] * W_conv[k, i]
        conv_out += b_conv
        # ReLU
        conv_out = np.maximum(conv_out, 0)
        # Global max pooling over time
        pooled = conv_out.max(axis=1)  # (B, K)
        # Linear
        logits = pooled @ W_lin + b_lin  # (B, C)
        return logits, pooled, conv_out

    def loss_grad(logits, y):
        # Softmax cross-entropy gradient
        B = logits.shape[0]
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        return probs / B  # (B, C)

    t = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, pooled, conv_out = forward(xb)
            g_logits = loss_grad(logits, yb)  # (B, C)

            # Gradients
            g_W_lin = pooled.T @ g_logits + L2 * W_lin
            g_b_lin = g_logits.sum(axis=0)
            g_pooled = g_logits @ W_lin.T  # (B, K)

            # Backprop through max pooling
            g_conv = np.zeros_like(conv_out)
            # For each filter, find max positions
            for k in range(K):
                max_pos = conv_out[:, :, k].argmax(axis=1)
                g_conv[np.arange(len(idx)), max_pos, k] = g_pooled[:, k]

            # Backprop through ReLU
            g_conv[conv_out <= 0] = 0

            # Backprop through convolution
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = g_conv.sum(axis=(0,1))
            B = xb.shape[0]
            pad = KERNEL // 2
            x_pad = np.pad(xb, ((0,0), (pad, pad)), mode='constant')
            for k in range(K):
                for i in range(KERNEL):
                    g_W_conv[k, i] = (x_pad[:, i:i+d] * g_conv[:, :, k]).sum()
            g_W_conv += L2 * W_conv

            grads = [g_W_conv, g_b_conv, g_W_lin, g_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    # Magic: 0x434F4E31 (ASCII "CON1" little-endian)
    magic = 0x434F4E31
    out = struct.pack("<5i", magic, d, K, KERNEL, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], KERNEL = hd[3], C = hd[4];
    if (d != 64 || KERNEL != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    // Expected size: 20 (header) + 4*d*2 (mean,std) + 4*K*KERNEL + 4*K + 4*K*C + 4*C
    long expected = 20 + 4L * d * 2 + 4L * K * KERNEL + 4L * K + 4L * K * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)K * KERNEL;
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

        // Convolution with zero padding (same length)
        int pad = KERNEL / 2;
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < K; f++) {
                float sum = b_conv[f];
                for (int ki = 0; ki < KERNEL; ki++) {
                    int idx = t + ki - pad;
                    float val = (idx >= 0 && idx < d) ? x_norm[idx] : 0.0f;
                    sum += val * W_conv[f * KERNEL + ki];
                }
                conv_out[t * K + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global max pooling
        for (int f = 0; f < K; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t * K + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < K; f++) {
                sum += pooled[f] * W_lin[f * C + c];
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