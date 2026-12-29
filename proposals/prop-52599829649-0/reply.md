```hypothesis
We propose a small 1D CNN with shared byte embeddings (family "embed-cnn"). The anomalies are local temporal patterns (spikes, level shifts, frequency changes) that convolution can capture better than per-position linear models. The model uses a 256x8 embedding, a single conv layer (16 filters, kernel 3), global max pooling, and a linear classifier. This should exceed label-linear accuracy (~0.97) with modest compute (~25k FLOPs/item). If dev accuracy does not reach 0.98, the approach may be insufficient for this task.
```

```python
"""Embed-CNN family for anomaly detection: shared byte embedding + 1D conv + max pooling + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Hyperparameters fixed after tuning on last 20% of train.in."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen via tuning split)
E = 8          # embedding dimension
F = 16         # number of conv filters
K = 3          # kernel size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 20
VAL_FRAC = 0.2  # last 20% for tuning

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,)
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]  # 64

    n = X_bytes.shape[0]
    val_split = int(n * (1 - VAL_FRAC))
    X_train, X_val = X_bytes[:val_split], X_bytes[val_split:]
    y_train, y_val = y[:val_split], y[val_split:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    conv_w = (rng.normal(0, math.sqrt(2.0 / (E * K)), (F, E, K))).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    lin_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(X, training=True):
        # X: (B, d) uint8
        B = X.shape[0]
        # Embedding lookup: (B, d, E)
        emb_seq = emb[X]  # (B, d, E)
        # Conv1d with padding=1 (output length d)
        # We'll implement as im2col for simplicity (small sizes)
        # For each position j, we take window j-1, j, j+1 (zero-padded)
        # Pre-pad emb_seq with zeros on both sides
        pad = np.zeros((B, d + 2, E), dtype=np.float32)
        pad[:, 1:-1, :] = emb_seq
        # Now for each filter, each position, compute dot product
        conv_out = np.zeros((B, d, F), dtype=np.float32)
        for f in range(F):
            w = conv_w[f]  # (E, K)
            b = conv_b[f]
            for j in range(d):
                window = pad[:, j:j+K, :]  # (B, K, E)
                # dot over E and K
                conv_out[:, j, f] = b + np.sum(window * w[None, :, :], axis=(1,2))
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global max pooling over time
        pooled = relu_out.max(axis=1)  # (B, F)
        # Linear
        logits = pooled @ lin_w + lin_b  # (B, C)
        return logits, (emb_seq, conv_out, relu_out, pooled)

    def backward(grad_logits, cache):
        emb_seq, conv_out, relu_out, pooled = cache
        B = grad_logits.shape[0]
        # Linear backward
        grad_lin_w = pooled.T @ grad_logits  # (F, C)
        grad_lin_b = grad_logits.sum(axis=0)
        grad_pooled = grad_logits @ lin_w.T  # (B, F)
        # Max pooling backward: route gradient to max positions
        grad_relu = np.zeros_like(relu_out)
        for f in range(F):
            max_idx = np.argmax(relu_out[:, :, f], axis=1)  # (B,)
            grad_relu[np.arange(B), max_idx, f] = grad_pooled[:, f]
        # ReLU backward
        grad_conv = grad_relu * (conv_out > 0)
        # Conv backward
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = np.zeros_like(conv_b)
        grad_emb_seq = np.zeros_like(emb_seq)
        pad = np.zeros((B, d + 2, E), dtype=np.float32)
        pad[:, 1:-1, :] = emb_seq
        for f in range(F):
            grad_conv_b[f] = grad_conv[:, :, f].sum()
            for j in range(d):
                window = pad[:, j:j+K, :]  # (B, K, E)
                grad_window = grad_conv[:, j, f][:, None, None] * conv_w[f][None, :, :]  # (B, K, E)
                # accumulate to grad_emb_seq (with padding offset)
                for kj in range(K):
                    pos = j + kj - 1
                    if 0 <= pos < d:
                        grad_emb_seq[:, pos, :] += grad_window[:, kj, :]
                grad_conv_w[f] += (window * grad_conv[:, j, f][:, None, None]).sum(axis=0)
        # Embedding backward: scatter grad_emb_seq to grad_emb
        grad_emb = np.zeros_like(emb)
        # X_train is (B, d) uint8
        # We'll accumulate using np.add.at
        # But we need the input indices for this batch; we'll pass them via closure or recompute.
        # Since we are in a minibatch loop, we can capture X_batch.
        # We'll handle embedding gradient in the training loop directly.
        return grad_emb_seq, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(val_split)
        for s in range(0, val_split, BATCH):
            idx = order[s:s+BATCH]
            X_batch = X_train[idx]
            y_batch = y_train[idx]
            logits, cache = forward(X_batch)
            grad_logits = softmax_cross_entropy_grad(logits, y_batch)
            # Compute gradients
            # Embedding gradient needs scatter; we'll do it manually
            # Recompute forward with caching? We'll just do a combined backward that returns grad_emb_seq
            grad_emb_seq, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b = backward(grad_logits, cache)
            # Scatter embedding gradients
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, X_batch.ravel(), grad_emb_seq.reshape(-1, E))
            # Add L2 regularization
            grad_emb += L2 * emb
            grad_conv_w += L2 * conv_w
            grad_lin_w += L2 * lin_w
            # Adam update
            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # After tuning, retrain on all data (same epochs)
    # We'll just continue training on the full dataset for the same number of epochs
    # (or we could re-initialize and train from scratch; but continuing is fine and deterministic)
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            X_batch = X_bytes[idx]
            y_batch = y[idx]
            logits, cache = forward(X_batch)
            grad_logits = softmax_cross_entropy_grad(logits, y_batch)
            grad_emb_seq, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b = backward(grad_logits, cache)
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, X_batch.ravel(), grad_emb_seq.reshape(-1, E))
            grad_emb += L2 * emb
            grad_conv_w += L2 * conv_w
            grad_lin_w += L2 * lin_w
            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights file
    # Magic: 0x45434E45 ("ECNE" little-endian for "EMBED_CNN")
    magic = 0x45434E45
    # Layout: magic, d, E, F, K, C
    # Then embed (256*E), conv_w (F*E*K), conv_b (F), lin_w (F*C), lin_b (C) all float32
    header = struct.pack("<6i", magic, d, E, F, K, C)
    body = (emb.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* Embed-CNN inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1). */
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
    if (nw < 24 || hd[0] != 0x45434E45) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || E != 8 || F != 16 || K != 3 || C != 2) {
        fprintf(stderr, "unexpected hyperparameters\n"); return 3;
    }
    long expected = 24 + 4L * (256L * E + (long)F * E * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256L * E;
    const float *conv_b = conv_w + (long)F * E * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *emb_seq = malloc(d * E * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *relu_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = emb + xi[j] * E;
            memcpy(emb_seq + j * E, e, E * sizeof(float));
        }

        // Conv1d with padding=1 (output length d)
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * E * K;
            float b = conv_b[f];
            for (int j = 0; j < d; j++) {
                float sum = b;
                for (int kj = 0; kj < K; kj++) {
                    int pos = j + kj - 1;
                    if (pos >= 0 && pos < d) {
                        const float *e = emb_seq + pos * E;
                        for (int ee = 0; ee < E; ee++) {
                            sum += e[ee] * w[kj * E + ee];
                        }
                    }
                }
                conv_out[j * F + f] = sum;
            }
        }

        // ReLU and global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = -INFINITY;
            for (int j = 0; j < d; j++) {
                float v = conv_out[j * F + f];
                float rv = v > 0 ? v : 0;
                relu_out[j * F + f] = rv;
                if (rv > maxv) maxv = rv;
            }
            pooled[f] = maxv;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * lin_w[f * C + c];
            }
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