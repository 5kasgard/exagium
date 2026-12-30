```hypothesis
Family: label-conv1d (1D convolution + global average pooling + linear).
Why: The 64-sample windows are time-series; anomalies (spike, level shift, frequency change) are local temporal patterns.
A small 1D conv (kernel=3, 16 filters) with weight sharing captures these patterns with far fewer parameters than the
per-position one-hot linear model, improving generalization on the 10% anomaly rate. Inference cost is ~5k FLOPs/item,
comparable to label-linear. If dev accuracy does not exceed label-linear by ≥0.5% absolute, or if CPU cost exceeds
label-linear by >2×, the family is not beneficial.
```
```python
"""label-conv1d: 1D conv (kernel=3, 16 filters) + ReLU + global avg pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
K = 3          # kernel size
F = 16         # number of filters
PAD = K // 2   # same padding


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

    # Normalize bytes to [0,1] float32
    X = X_bytes.astype(np.float32) / 255.0   # (n, d)

    # Split off last 20% for tuning (validation) -- but we train on all train.in per rules.
    # We'll just train on all data with fixed epochs.

    rng = np.random.default_rng(SEED)

    # Initialize weights
    # conv_weight: (F, K)  -- 1 input channel
    # conv_bias:   (F,)
    # linear_weight: (C, F)
    # linear_bias:   (C,)
    scale = math.sqrt(6.0 / (K + F))
    conv_w = (rng.uniform(-1, 1, (F, K)) * scale).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    scale2 = math.sqrt(6.0 / (F + C))
    lin_w = (rng.uniform(-1, 1, (C, F)) * scale2).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward_batch(xb):
        """xb: (B, d) -> logits (B, C)"""
        B = xb.shape[0]
        # Convolution with same padding
        # We'll implement as im2col for simplicity (small K, d)
        # Output shape: (B, F, d)
        conv_out = np.zeros((B, F, d), np.float32)
        for f in range(F):
            for k in range(K):
                idx = k - PAD
                if idx >= 0:
                    conv_out[:, f, idx:] += xb[:, :-idx] * conv_w[f, k]
                else:
                    conv_out[:, f, :idx] += xb[:, -idx:] * conv_w[f, k]
            conv_out[:, f, :] += conv_b[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global average pooling over time
        pooled = conv_out.mean(axis=2)          # (B, F)
        # Linear
        logits = pooled @ lin_w.T + lin_b       # (B, C)
        return logits, conv_out, pooled

    def softmax_grad(logits, yy):
        # logits: (B, C), yy: (B,)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return probs / len(yy)   # (B, C)

    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, conv_out, pooled = forward_batch(xb)
            g_logits = softmax_grad(logits, yb)          # (B, C)

            # Gradients for linear layer
            g_lin_w = g_logits.T @ pooled + L2 * lin_w   # (C, F)
            g_lin_b = g_logits.sum(axis=0)               # (C,)

            # Backprop through pooling: g_pooled = g_logits @ lin_w  (B, F)
            g_pooled = g_logits @ lin_w                  # (B, F)
            # Backprop through avg pool: divide by d
            g_conv_out = g_pooled[:, :, None] / d        # (B, F, d)
            # Backprop through ReLU
            g_conv_out[conv_out <= 0] = 0.0

            # Gradients for conv layer
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = g_conv_out.sum(axis=(0, 2))       # (F,)
            for f in range(F):
                for k in range(K):
                    idx_k = k - PAD
                    if idx_k >= 0:
                        g_conv_w[f, k] = np.sum(g_conv_out[:, f, idx_k:] * xb[:, :-idx_k])
                    else:
                        g_conv_w[f, k] = np.sum(g_conv_out[:, f, :idx_k] * xb[:, -idx_k:])
            g_conv_w += L2 * conv_w

            grads = [g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic: 0x434F4E31 ('CON1')
    # Header: magic, d, F, K, C
    # Then conv_w (F*K), conv_b (F), lin_w (C*F), lin_b (C) as float32 little-endian
    header = struct.pack("<5i", 0x434F4E31, d, F, K, C)
    body = (
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        lin_w.astype("<f4").tobytes() +
        lin_b.astype("<f4").tobytes()
    )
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
    if (nw < 20 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K != 3) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)F * K + F + (long)C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += (long)F * K;
    const float *conv_b = p; p += F;
    const float *lin_w  = p; p += (long)C * F;
    const float *lin_b  = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float *conv_out = malloc(sizeof(float) * F * d);
    float *pooled   = malloc(sizeof(float) * F);
    float *logits   = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Convert to float [0,1]
        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = xi[j] * (1.0f / 255.0f);

        // Convolution + bias
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1; // K=3, pad=1
                    if (idx >= 0 && idx < d) acc += xf[idx] * conv_w[f * K + kk];
                }
                conv_out[f * d + j] = acc > 0.0f ? acc : 0.0f; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_out[f * d + j];
            pooled[f] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float acc = lin_b[c];
            for (int f = 0; f < F; f++) acc += pooled[f] * lin_w[c * F + f];
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(conv_out); free(pooled); free(logits);
    return 0;
}
```