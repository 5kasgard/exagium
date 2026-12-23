```hypothesis
Family: label-cnn1d (1D convolutional network with per-position byte embeddings).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a 1D convolutional layer can detect with translation invariance, while a linear model treats each time step independently. Per-position learned embeddings capture non-linear quantization effects.
Failure indicator: Dev accuracy not higher than label-linear, or inference cost per item exceeds 2× label-linear.
```
```python
"""label-cnn1d: 1D CNN with per-position byte embeddings for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture:
  - Embedding: per-position (64) lookup table [256, E] (E=4)
  - Conv1D: kernel size 5, 8 filters, stride 1, same padding (replicate boundaries)
  - ReLU
  - Global average pooling over 64 positions -> 8 features
  - Linear: 8 -> 2 classes
Training: Adam lr=1e-3, L2=1e-4, batch=64, epochs=50, seed=1 (deterministic)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
E = 4          # embedding dimension
F = 8          # number of filters
K = 5          # kernel size (odd)
C = 2          # classes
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

def softmax_cross_entropy_grad(logits, y):
    # logits: (N, C), y: (N,)
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return (probs / N).astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embeddings: [d, 256, E]
    emb = (rng.normal(0, 1, (d, 256, E)) * math.sqrt(2.0 / (256 * E))).astype(np.float32)
    # Conv weights: [F, E, K]
    W_conv = (rng.normal(0, 1, (F, E, K)) * math.sqrt(2.0 / (E * K))).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    # Linear weights: [F, C]
    W_lin = (rng.normal(0, 1, (F, C)) * math.sqrt(2.0 / F)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [emb, W_conv, b_conv, W_lin, b_lin]
    # Adam state: (m, v) for each param
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    pad = K // 2

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]          # (B, d)
            yb = y[idx]                # (B,)
            B = len(idx)

            # Forward
            # Embedding lookup: (B, d, E)
            x_emb = emb[np.arange(d)[None, :, None], xb[:, :, None], np.arange(E)[None, None, :]]
            # Pad for same convolution: replicate boundaries
            # x_padded: (B, d + 2*pad, E)
            x_padded = np.concatenate([
                x_emb[:, :1].repeat(pad, axis=1),
                x_emb,
                x_emb[:, -1:].repeat(pad, axis=1)
            ], axis=1)
            # Convolution: im2col
            # We'll compute output directly with loops for clarity (small sizes)
            conv_out = np.zeros((B, d, F), np.float32)
            for b in range(B):
                for f in range(F):
                    for i in range(d):
                        window = x_padded[b, i:i+K]   # (K, E)
                        conv_out[b, i, f] = np.dot(window.ravel(), W_conv[f].ravel()) + b_conv[f]
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global average pooling
            pooled = relu_out.mean(axis=1)   # (B, F)
            # Linear
            logits = pooled @ W_lin + b_lin   # (B, C)

            # Loss gradient
            grad_logits = softmax_cross_entropy_grad(logits, yb)   # (B, C)

            # Backward
            # Linear
            grad_W_lin = pooled.T @ grad_logits + L2 * W_lin   # (F, C)
            grad_b_lin = grad_logits.sum(axis=0)               # (C,)
            grad_pooled = grad_logits @ W_lin.T                # (B, F)

            # Global average pooling: distribute equally
            grad_relu = grad_pooled[:, None, :] / d            # (B, 1, F) -> broadcast to (B, d, F)

            # ReLU
            grad_conv = grad_relu * (conv_out > 0)             # (B, d, F)

            # Convolution
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            grad_x_padded = np.zeros_like(x_padded)
            for b in range(B):
                for f in range(F):
                    for i in range(d):
                        window = x_padded[b, i:i+K]   # (K, E)
                        g = grad_conv[b, i, f]
                        grad_W_conv[f] += g * window.ravel()
                        grad_b_conv[f] += g
                        grad_x_padded[b, i:i+K] += g * W_conv[f]
            grad_W_conv += L2 * W_conv

            # Remove padding from grad_x_padded to get grad_x_emb
            grad_x_emb = grad_x_padded[:, pad:pad+d, :]   # (B, d, E)

            # Embedding lookup gradient: accumulate per (position, byte)
            grad_emb = np.zeros_like(emb)
            for b in range(B):
                for j in range(d):
                    byte_val = xb[b, j]
                    grad_emb[j, byte_val] += grad_x_emb[b, j]

            grads = [grad_emb, grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Magic: 0x434E4E31 ('CNN1')
    # int32: d, E, F, K, C
    # floats: emb[d*256*E], W_conv[F*E*K], b_conv[F], W_lin[F*C], b_lin[C]
    header = struct.pack("<5i", 0x434E4E31, d, E, F, K, C)
    # Ensure row-major (C-contiguous)
    emb_f = emb.astype("<f4").ravel()
    W_conv_f = W_conv.astype("<f4").ravel()
    b_conv_f = b_conv.astype("<f4")
    W_lin_f = W_lin.astype("<f4").ravel()
    b_lin_f = b_lin.astype("<f4")
    out = header + emb_f.tobytes() + W_conv_f.tobytes() + b_conv_f.tobytes() + W_lin_f.tobytes() + b_lin_f.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0 or 1). */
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
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || E != 4 || F != 8 || K != 5 || C != 2) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    size_t expected = 24
        + (size_t)d * 256 * E * 4
        + (size_t)F * E * K * 4
        + (size_t)F * 4
        + (size_t)F * C * 4
        + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *emb = p; p += d * 256 * E;
    const float *W_conv = p; p += F * E * K;
    const float *b_conv = p; p += F;
    const float *W_lin = p; p += F * C;
    const float *b_lin = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int pad = K / 2;

    // Buffers
    float *x_emb = malloc(d * E * sizeof(float));
    float *x_padded = malloc((d + 2*pad) * E * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = emb + (j * 256 + xi[j]) * E;
            memcpy(x_emb + j * E, e, E * sizeof(float));
        }

        // Pad (replicate boundaries)
        for (int j = 0; j < pad; j++) {
            memcpy(x_padded + j * E, x_emb, E * sizeof(float));
        }
        memcpy(x_padded + pad * E, x_emb, d * E * sizeof(float));
        for (int j = 0; j < pad; j++) {
            memcpy(x_padded + (pad + d + j) * E, x_emb + (d-1) * E, E * sizeof(float));
        }

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * E * K;
            float bias = b_conv[f];
            for (int j = 0; j < d; j++) {
                float sum = bias;
                const float *window = x_padded + j * E;
                for (int kk = 0; kk < K; kk++) {
                    for (int e = 0; e < E; e++) {
                        sum += window[kk * E + e] * wf[kk * E + e];
                    }
                }
                conv_out[j * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += conv_out[j * F + f];
            pooled[f] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_lin[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }

    free(x_emb); free(x_padded); free(conv_out); free(pooled); free(logits);
    free(wb); if (x) free(x);
    return 0;
}
```