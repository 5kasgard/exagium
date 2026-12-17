```hypothesis
Family: label-tcn (Tiny Convolutional Network). Anomalies are local temporal patterns (spikes, level shifts, frequency changes) invisible to per-byte linear models. A 1D CNN with shared byte embeddings (256→8), kernel-3 conv (8 channels), ReLU, global average pooling, and linear head captures these patterns with ~2.3k parameters. If dev accuracy does not exceed label-linear by ≥1%, the inductive bias is insufficient.
```
```python
"""label-tcn: Tiny 1D CNN with shared byte embeddings for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only. Exports custom binary format."""
import json, math, struct, sys

import numpy as np

# Architecture
E = 8        # embedding dim
H = 8        # conv channels
K = 3        # kernel size
C = 2        # classes (from card)
SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 30
L2 = 1e-5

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
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B  # (B, C)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    C = card["classes"]         # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding: (256, E)
    W_emb = rng.normal(0, 0.1, (256, E)).astype(np.float32)
    # Conv: (H, K, E)
    W_conv = rng.normal(0, math.sqrt(2.0 / (K * E)), (H, K, E)).astype(np.float32)
    b_conv = np.zeros(H, np.float32)
    # FC: (H, C)
    W_fc = rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_emb, W_conv, b_conv, W_fc, b_fc]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]           # (B, d)
            yb = y[idx]           # (B,)
            B = len(yb)

            # Forward
            # Embedding: (B, d, E)
            x_emb = W_emb[xb]     # (B, d, E)

            # Conv1d with zero padding: (B, d, H)
            # For each position i, kernel covers i-1, i, i+1
            h = np.zeros((B, d, H), np.float32)
            for ki in range(K):
                pos = ki - 1  # -1, 0, 1
                if pos == -1:
                    x_shift = np.concatenate([np.zeros((B, 1, E), np.float32), x_emb[:, :-1]], axis=1)
                elif pos == 1:
                    x_shift = np.concatenate([x_emb[:, 1:], np.zeros((B, 1, E), np.float32)], axis=1)
                else:
                    x_shift = x_emb
                # x_shift: (B, d, E), W_conv[:, ki, :]: (H, E)
                # h += x_shift @ W_conv[:, ki, :].T
                h += np.einsum('bde,he->bdh', x_shift, W_conv[:, ki, :])
            h += b_conv  # (H,) broadcast

            # ReLU
            h_relu = np.maximum(h, 0)

            # Global average pool: (B, H)
            p = h_relu.mean(axis=1)

            # FC: (B, C)
            logits = p @ W_fc + b_fc

            # Loss gradient
            g_logits = softmax_cross_entropy_grad(logits, yb)  # (B, C)

            # Backward
            # FC
            g_W_fc = p.T @ g_logits                            # (H, C)
            g_b_fc = g_logits.sum(axis=0)                      # (C,)
            g_p = g_logits @ W_fc.T                            # (B, H)

            # Pooling
            g_h_relu = g_p[:, None, :] / d                     # (B, 1, H) -> broadcast to (B, d, H)

            # ReLU
            g_h = g_h_relu * (h > 0)                           # (B, d, H)

            # Conv
            g_W_conv = np.zeros_like(W_conv)                   # (H, K, E)
            g_b_conv = g_h.sum(axis=(0, 1))                    # (H,)
            g_x_emb = np.zeros_like(x_emb)                     # (B, d, E)

            for ki in range(K):
                pos = ki - 1
                if pos == -1:
                    x_shift = np.concatenate([np.zeros((B, 1, E), np.float32), x_emb[:, :-1]], axis=1)
                    # g_x_emb for this shift: g_h @ W_conv[:, ki, :]
                    # g_x_emb[:, :-1] += g_h[:, :] @ W_conv[:, ki, :]
                    g_x_emb[:, :-1] += np.einsum('bdh,he->bde', g_h, W_conv[:, ki, :])
                elif pos == 1:
                    x_shift = np.concatenate([x_emb[:, 1:], np.zeros((B, 1, E), np.float32)], axis=1)
                    g_x_emb[:, 1:] += np.einsum('bdh,he->bde', g_h, W_conv[:, ki, :])
                else:
                    x_shift = x_emb
                    g_x_emb += np.einsum('bdh,he->bde', g_h, W_conv[:, ki, :])
                # Weight gradient
                g_W_conv[:, ki, :] = np.einsum('bde,bdh->he', x_shift, g_h)

            # Embedding
            g_W_emb = np.zeros_like(W_emb)
            # g_x_emb: (B, d, E), xb: (B, d) uint8
            # Accumulate per byte value
            for byte_val in range(256):
                mask = (xb == byte_val)  # (B, d)
                if mask.any():
                    g_W_emb[byte_val] = g_x_emb[mask].sum(axis=0)

            # L2 regularization gradients
            g_W_emb += L2 * W_emb
            g_W_conv += L2 * W_conv
            g_W_fc += L2 * W_fc

            grads = [g_W_emb, g_W_conv, g_b_conv, g_W_fc, g_b_fc]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    # Header: magic, d, E, K, H, C (6 int32)
    magic = 0x434E5631  # 'CNV1'
    header = struct.pack("<6i", magic, d, E, K, H, C)
    # Arrays in order: W_emb, W_conv, b_conv, W_fc, b_fc (all float32 little-endian)
    body = (W_emb.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() +
            b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-tcn inference: ./infer weights.bin in.rec N
 * Tiny 1D CNN with shared byte embeddings. Reads N records of 64 bytes, writes N output records (1 byte class). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 24 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], H = hd[4], C = hd[5];
    if (d != 64 || E != 8 || K != 3 || H != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 24 + 4 * (256*E + H*K*E + H + H*C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: %ld vs %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 6);
    const float *W_emb = ptr; ptr += 256 * E;
    const float *W_conv = ptr; ptr += H * K * E;
    const float *b_conv = ptr; ptr += H;
    const float *W_fc = ptr; ptr += H * C;
    const float *b_fc = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float x_emb[64][8];
    float h_conv[64][8];
    float pooled[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding
        for (int t = 0; t < d; t++) {
            const float *emb = W_emb + xi[t] * E;
            for (int e = 0; e < E; e++) x_emb[t][e] = emb[e];
        }

        // Conv1d with zero padding, kernel indices 0,1,2 -> positions t-1, t, t+1
        for (int t = 0; t < d; t++) {
            for (int h = 0; h < H; h++) {
                float sum = b_conv[h];
                for (int ki = 0; ki < K; ki++) {
                    int src = t + ki - 1;
                    if (src >= 0 && src < d) {
                        const float *w = W_conv + (h * K + ki) * E;
                        for (int e = 0; e < E; e++) sum += x_emb[src][e] * w[e];
                    }
                }
                h_conv[t][h] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global average pooling
        for (int h = 0; h < H; h++) {
            float acc = 0.0f;
            for (int t = 0; t < d; t++) acc += h_conv[t][h];
            pooled[h] = acc / d;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int h = 0; h < H; h++) sum += pooled[h] * W_fc[h * C + c];
            scores[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```