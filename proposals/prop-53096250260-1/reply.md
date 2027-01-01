```hypothesis
Family: label-tinycnn (1D CNN with shared byte embeddings, kernel=3, 16 filters, global max pooling, linear head).
Why: The data are 64-sample time series where anomalies (spikes, level shifts, frequency changes) are local or global patterns. A small CNN shares pattern detectors across time, unlike per-position linear embeddings, and max pooling aggregates the strongest anomaly signal. This should beat label-linear on dev accuracy while staying very fast (≈25k multiply-adds/item).
Failure: If dev accuracy ≤ label-linear or inference cost (instructions/item) exceeds label-linear by >2×.
```

```python
"""label-tinycnn: 1D CNN with shared embeddings, global max pooling, linear head.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
E = 8        # embedding dimension
F = 16       # number of filters
K = 3        # kernel size (odd)
PAD = K // 2
C = 2        # classes (fixed by task)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    """Return gradient of loss w.r.t logits, shape (B, C)."""
    B = logits.shape[0]
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    assert card["classes"] == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / E)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    params = [emb, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x = X_bytes[idx]          # (B, 64) uint8
            yy = y[idx]               # (B,)
            B = x.shape[0]

            # Forward
            x_emb = emb[x]            # (B, 64, E)
            # Pad time dimension
            x_pad = np.pad(x_emb, ((0,0),(PAD,PAD),(0,0)), mode='constant')
            # Create patches (B, 64, K, E)
            patches = np.zeros((B, 64, K, E), dtype=np.float32)
            for i in range(64):
                patches[:, i] = x_pad[:, i:i+K]
            conv_out = np.einsum('btke,fek->btf', patches, conv_w) + conv_b  # (B, 64, F)
            relu = np.maximum(conv_out, 0)
            # Global max pooling with indices
            max_idx = np.argmax(relu, axis=1)   # (B, F)
            pooled = relu[np.arange(B)[:, None], max_idx, np.arange(F)]  # (B, F)
            logits = pooled @ fc_w + fc_b       # (B, 2)

            # Backward
            g_logits = softmax_cross_entropy_grad(logits, yy)   # (B, 2)
            g_fc_w = pooled.T @ g_logits + L2 * fc_w
            g_fc_b = g_logits.sum(axis=0)
            g_pooled = g_logits @ fc_w.T                        # (B, F)

            # Max pooling gradient
            g_relu = np.zeros_like(relu)
            g_relu[np.arange(B)[:, None], max_idx, np.arange(F)] = g_pooled

            # ReLU gradient
            g_conv_out = g_relu * (conv_out > 0)                # (B, 64, F)

            # Convolution gradients
            g_conv_w = np.einsum('btke,btf->fek', patches, g_conv_out) + L2 * conv_w
            g_conv_b = g_conv_out.sum(axis=(0,1))

            # Gradient w.r.t patches
            g_patches = np.einsum('btf,fek->btke', g_conv_out, conv_w)  # (B, 64, K, E)

            # Accumulate to padded embeddings
            g_x_pad = np.zeros_like(x_pad)
            for i in range(64):
                g_x_pad[:, i:i+K] += g_patches[:, i]
            g_x_emb = g_x_pad[:, PAD:PAD+64]  # (B, 64, E)

            # Embedding gradient (scatter add)
            g_emb = np.zeros_like(emb)
            np.add.at(g_emb, x, g_x_emb)

            grads = [g_emb, g_conv_w, g_conv_b, g_fc_w, g_fc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x54434E31  # 'TCN1'
    header = struct.pack("<5i", magic, d, E, F, K)
    # Order: emb (256,E), conv_w (F,E,K), conv_b (F), fc_w (F,2), fc_b (2)
    body = (emb.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4];
    const int C = 2;
    const int PAD = K / 2;
    if (d != 64 || E != 8 || F != 16 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (256L * E + F * E * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *conv_w = emb + 256L * E;
    const float *conv_b = conv_w + (long)F * E * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(64 * E * sizeof(float));
    float *conv_out = malloc(64 * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < 64; t++) {
            const float *e = emb + (long)xi[t] * E;
            memcpy(x_emb + t * E, e, E * sizeof(float));
        }

        // Convolution (valid on padded, so output length 64)
        for (int t = 0; t < 64; t++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int src_t = t + kk - PAD;
                    if (src_t >= 0 && src_t < 64) {
                        const float *patch = x_emb + src_t * E;
                        const float *w = conv_w + ((long)f * E + 0) * K + kk;
                        for (int e = 0; e < E; e++) sum += patch[e] * w[e * K];
                    }
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0; // ReLU fused
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < 64; t++) {
                float v = conv_out[t * F + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```