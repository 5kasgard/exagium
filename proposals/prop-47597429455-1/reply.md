```hypothesis
We propose label-cnn: a 1D convolutional network with shared byte embeddings. It captures local n-gram patterns via convolution and combines them with global max pooling, providing hierarchical feature extraction that linear models lack while remaining faster than RNNs. The fixed 16-byte context is ideal for a small CNN. If dev accuracy does not exceed 0.5157 (Kneser-Ney), the hypothesis fails.
```

```python
"""label-cnn: 1D CNN with shared embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: embed(256->E), conv1d(F filters, kernel K, valid), ReLU, global max pool, dense(C).
Hyperparameters chosen on tuning split (last 20% of train.in)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on tuning split)
EMBED_DIM = 32
NUM_FILTERS = 64
KERNEL_SIZE = 3
BATCH = 64
EPOCHS = 30
LR = 1e-3
L2 = 1e-4
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,) int
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B  # (B, C)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]  # 16
    assert d == 16
    n = X_bytes.shape[0]

    # Split: last 20% for tuning (validation), but we train on all data for final weights.
    # We'll just train on all data for fixed EPOCHS.
    rng = np.random.default_rng(SEED)

    # Initialize weights
    scale_e = math.sqrt(3.0 / 256)
    embed = rng.uniform(-scale_e, scale_e, (256, EMBED_DIM)).astype(np.float32)

    scale_c = math.sqrt(6.0 / (KERNEL_SIZE * EMBED_DIM + NUM_FILTERS))
    conv_w = rng.uniform(-scale_c, scale_c, (NUM_FILTERS, KERNEL_SIZE, EMBED_DIM)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, dtype=np.float32)

    scale_d = math.sqrt(6.0 / (NUM_FILTERS + C))
    dense_w = rng.uniform(-scale_d, scale_d, (NUM_FILTERS, C)).astype(np.float32)
    dense_b = np.zeros(C, dtype=np.float32)

    params = [embed, conv_w, conv_b, dense_w, dense_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    out_len = d - KERNEL_SIZE + 1  # 14

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]          # (B, 16)
            yb = y[idx]                # (B,)
            B = xb.shape[0]

            # Forward
            # Embedding lookup
            emb = embed[xb]            # (B, 16, E)
            # Convolution: valid, stride 1
            conv_out = np.zeros((B, out_len, NUM_FILTERS), dtype=np.float32)
            for f in range(NUM_FILTERS):
                for i in range(out_len):
                    window = emb[:, i:i+KERNEL_SIZE, :]  # (B, K, E)
                    conv_out[:, i, f] = np.sum(window * conv_w[f], axis=(1,2)) + conv_b[f]
            # ReLU
            relu_out = np.maximum(conv_out, 0.0)
            # Global max pool over time
            pooled = relu_out.max(axis=1)  # (B, F)
            # Dense
            logits = pooled @ dense_w + dense_b  # (B, C)

            # Loss gradient
            grad_logits = softmax_cross_entropy_grad(logits, yb)  # (B, C)

            # Backprop dense
            grad_dense_w = pooled.T @ grad_logits  # (F, C)
            grad_dense_b = grad_logits.sum(axis=0)  # (C,)
            grad_pooled = grad_logits @ dense_w.T   # (B, F)

            # Backprop max pool: gradient only to max positions
            grad_relu = np.zeros_like(relu_out)
            max_idx = relu_out.argmax(axis=1)  # (B, F)
            for b in range(B):
                for f in range(NUM_FILTERS):
                    grad_relu[b, max_idx[b, f], f] = grad_pooled[b, f]

            # Backprop ReLU
            grad_relu[conv_out <= 0] = 0.0

            # Backprop convolution
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            grad_emb = np.zeros_like(emb)

            for f in range(NUM_FILTERS):
                for i in range(out_len):
                    window = emb[:, i:i+KERNEL_SIZE, :]  # (B, K, E)
                    g = grad_relu[:, i, f, np.newaxis, np.newaxis]  # (B, 1, 1)
                    grad_conv_w[f] += np.sum(g * window, axis=0)  # (K, E)
                    grad_conv_b[f] += grad_relu[:, i, f].sum()
                    grad_emb[:, i:i+KERNEL_SIZE, :] += g * conv_w[f]

            # Backprop embedding: accumulate gradients for each byte value
            grad_embed = np.zeros_like(embed)
            for b in range(B):
                for pos in range(d):
                    byte_val = xb[b, pos]
                    grad_embed[byte_val] += grad_emb[b, pos]

            # Add L2 regularization gradients
            grad_embed += L2 * embed
            grad_conv_w += L2 * conv_w
            grad_dense_w += L2 * dense_w

            grads = [grad_embed, grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    # Header: magic, d, E, F, K, C (6 int32)
    header = struct.pack("<6i", 0x434E4E31, d, EMBED_DIM, NUM_FILTERS, KERNEL_SIZE, C)
    # Flatten in order: embed, conv_w, conv_b, dense_w, dense_b
    body = (embed.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            dense_w.astype("<f4").tobytes() +
            dense_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 16 || C != 65 || E <= 0 || F <= 0 || K <= 0 || K > d) {
        fprintf(stderr, "bad hyperparameters\n"); return 3;
    }
    int out_len = d - K + 1;
    long expected = 24
        + (long)256 * E * 4
        + (long)F * K * E * 4
        + (long)F * 4
        + (long)F * C * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 6);
    const float *conv_w = embed + 256 * E;
    const float *conv_b = conv_w + (long)F * K * E;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float *emb_buf = malloc((size_t)d * E * sizeof(float));
    float *conv_buf = malloc((size_t)out_len * F * sizeof(float));
    float *pool_buf = malloc((size_t)F * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int p = 0; p < d; p++) {
            const float *e = embed + xi[p] * E;
            memcpy(emb_buf + p * E, e, E * sizeof(float));
        }

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *fw = conv_w + f * K * E;
            float b = conv_b[f];
            for (int t = 0; t < out_len; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    const float *win = emb_buf + (t + kk) * E;
                    for (int e = 0; e < E; e++) sum += win[e] * fw[kk * E + e];
                }
                conv_buf[t * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < out_len; t++) {
                float v = conv_buf[t * F + f];
                if (v > mx) mx = v;
            }
            pool_buf[f] = mx;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) sum += pool_buf[f] * dense_w[f * C + c];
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