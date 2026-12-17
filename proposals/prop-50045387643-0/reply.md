```hypothesis
Family: label-cnn1d (tiny 1D CNN with per-position normalization).  
Why: The anomaly windows are 64-sample quantized sinusoids where 10% contain a local perturbation (spike, level shift, or frequency change). A linear model on independent byte positions cannot capture these local temporal patterns. A 1D convolution with kernel size 3, 8 filters, ReLU, global average pooling, and a 2-class dense head can detect such patterns with ~1500 multiply-adds per window. Per-position z-scoring (like label-linear) handles the sinusoid's non-stationary mean/variance.  
Failure signal: Dev accuracy ≤ label-linear (≈90%) or CPU cost per item > 2× label-linear.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte windows.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1D(8 filters, kernel=3, stride=1, valid) -> ReLU
-> GlobalAvgPool -> Dense(2). Cross-entropy, Adam, L2.
Exports binary weights: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d],
W_conv[F][K], b_conv[F], W_dense[F][C], b_dense[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
NUM_FILTERS = 8
KERNEL_SIZE = 3
MAGIC = 0x434E4E31  # 'CNN1'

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
    C = card["classes"]
    assert C == 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Per-position normalization (z-score)
    mu = X_bytes.mean(axis=0).astype(np.float32)
    sd = X_bytes.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X = (X_bytes.astype(np.float32) - mu) / sd  # (n, d)

    # Model parameters
    rng = np.random.default_rng(SEED)
    # Conv weights: (F, K)
    W_conv = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    # Dense weights: (F, C)
    W_dense = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    b_dense = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Output length after valid convolution
    out_len = d - KERNEL_SIZE + 1

    def forward_batch(x_batch):
        # x_batch: (B, d)
        B = x_batch.shape[0]
        # Convolution: (B, F, out_len)
        conv_out = np.zeros((B, NUM_FILTERS, out_len), np.float32)
        for f in range(NUM_FILTERS):
            for k in range(KERNEL_SIZE):
                conv_out[:, f, :] += x_batch[:, k:k+out_len] * W_conv[f, k]
            conv_out[:, f, :] += b_conv[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global average pooling: (B, F)
        pooled = conv_out.mean(axis=2)
        # Dense
        logits = pooled @ W_dense + b_dense  # (B, C)
        return logits, pooled, conv_out

    def loss_grad(logits, y_batch):
        # Softmax cross-entropy gradient w.r.t logits
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        return probs / B  # (B, C)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            logits, pooled, conv_out = forward_batch(x_batch)
            g_logits = loss_grad(logits, y_batch)  # (B, C)

            # Gradients for dense
            g_W_dense = pooled.T @ g_logits + L2 * W_dense  # (F, C)
            g_b_dense = g_logits.sum(axis=0)                # (C,)

            # Gradient through pooling: (B, F, out_len)
            g_pooled = g_logits @ W_dense.T  # (B, F)
            g_conv_out = g_pooled[:, :, None] / out_len  # (B, F, out_len)

            # ReLU gradient
            g_conv_out[conv_out <= 0] = 0.0

            # Conv gradients
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    # x_batch[:, k:k+out_len] shape (B, out_len)
                    # g_conv_out[:, f, :] shape (B, out_len)
                    g_W_conv[f, k] = np.sum(x_batch[:, k:k+out_len] * g_conv_out[:, f, :]) + L2 * W_conv[f, k]
                g_b_conv[f] = np.sum(g_conv_out[:, f, :])

            grads = [g_W_conv, g_b_conv, g_W_dense, g_b_dense]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # header: magic, d, F, K, C
    header = struct.pack("<5I", MAGIC, d, NUM_FILTERS, KERNEL_SIZE, C)
    body = (
        mu.astype("<f4").tobytes() +
        sd.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_dense.astype("<f4").tobytes() +
        b_dense.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output record: 1 byte class (0 or 1).
 * Weights format: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d],
 * W_conv[F][K], b_conv[F], W_dense[F][C], b_dense[C]. */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (C != 2 || K != 3 || d != 64 || F != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int out_len = d - K + 1;  // 62
    size_t expected_floats = 2*d + F*K + F + F*C + C;
    if (nw != 20 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + F*K;
    const float *W_dense = b_conv + F;
    const float *b_dense = W_dense + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(F * out_len * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution + bias
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f*K;
            float bf = b_conv[f];
            for (int p = 0; p < out_len; p++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) {
                    sum += x_norm[p + kk] * wf[kk];
                }
                conv_out[f*out_len + p] = sum > 0 ? sum : 0;  // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int p = 0; p < out_len; p++) sum += conv_out[f*out_len + p];
            pooled[f] = sum / out_len;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_dense[f*C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```