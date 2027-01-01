```hypothesis
A tiny 1D CNN with byte embeddings, a single convolutional layer (kernel 3, 8 filters), ReLU, global max-pooling, and a linear head. The convolution captures local spike/shift patterns; embeddings give per-byte non-linearity. Global max-pooling is shift-invariant to anomaly position. Expected to exceed linear (0.9695) and approach featlog (0.9795) at similar cost. If dev accuracy ≤ 0.97, the architecture is insufficient.
```
```python
"""CNN family for anomaly: byte embeddings -> 1D conv (kernel 3, 8 filters) -> ReLU -> global max pool -> linear.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Exports weights as float32 little-endian.
Magic 0x434E4E31 ('CNN1'), then d, E, K, C_out, C; then embedding[256*E], W_conv[C_out*E*K], b_conv[C_out], W_lin[C_out*C], b_lin[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
E = 4          # embedding size
K = 3          # kernel size
C_out = 8      # number of filters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    L = d - K + 1  # conv output length

    rng = np.random.default_rng(SEED)

    # Parameters
    emb = (rng.normal(0, 1, (256, E)) * math.sqrt(2.0 / 256)).astype(np.float32)
    W_conv = (rng.normal(0, 1, (C_out, E, K)) * math.sqrt(2.0 / (E * K))).astype(np.float32)
    b_conv = np.zeros(C_out, np.float32)
    W_lin = (rng.normal(0, 1, (C_out, C)) * math.sqrt(2.0 / C_out)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [emb, W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute one-hot for y
    y_onehot = np.zeros((n, C), np.float32)
    y_onehot[np.arange(n), y] = 1.0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]           # (B, d)
            yb = y_onehot[idx]    # (B, C)
            B = xb.shape[0]

            # Forward
            # Embedding lookup: (B, d, E)
            x_emb = emb[xb]                       # (B, d, E)
            # Convolution: im2col -> (B, L, E*K)
            x_col = np.lib.stride_tricks.sliding_window_view(x_emb, K, axis=1)  # (B, L, E, K)
            x_col = x_col.reshape(B, L, E * K)     # (B, L, E*K)
            # W_conv: (C_out, E*K)
            W_conv_flat = W_conv.reshape(C_out, E * K)
            # conv_out = x_col @ W_conv_flat.T + b_conv  -> (B, L, C_out)
            conv_out = x_col @ W_conv_flat.T + b_conv
            # ReLU
            h = np.maximum(conv_out, 0)
            # Global max pool over L -> (B, C_out)
            pool = h.max(axis=1)
            # Linear
            logits = pool @ W_lin + b_lin           # (B, C)
            # Softmax
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # Loss gradient: dL/dlogits = (probs - yb) / B
            grad_logits = (probs - yb) / B

            # Backprop linear
            grad_W_lin = pool.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_lin.T       # (B, C_out)

            # Backprop max pool: route gradient to max positions
            # h shape (B, L, C_out), pool = max over L
            # For each batch and channel, find argmax over L
            max_idx = h.argmax(axis=1)              # (B, C_out)
            grad_h = np.zeros_like(h)
            # Use advanced indexing to add gradients
            b_idx = np.arange(B)[:, None]           # (B, 1)
            c_idx = np.arange(C_out)[None, :]       # (1, C_out)
            grad_h[b_idx, max_idx, c_idx] += grad_pool

            # Backprop ReLU
            grad_conv_out = grad_h * (conv_out > 0)

            # Backprop convolution
            # grad_conv_out: (B, L, C_out)
            # x_col: (B, L, E*K)
            grad_W_conv_flat = grad_conv_out.transpose(2, 0, 1).reshape(C_out, -1) @ x_col.reshape(-1, E * K)
            grad_W_conv_flat /= B
            grad_W_conv_flat += L2 * W_conv_flat
            grad_b_conv = grad_conv_out.sum(axis=(0, 1))
            grad_x_col = grad_conv_out @ W_conv_flat   # (B, L, E*K)
            grad_x_col = grad_x_col.reshape(B, L, E, K)

            # Backprop embedding: grad_x_emb from grad_x_col via sliding window view
            grad_x_emb = np.zeros_like(x_emb)
            # For each kernel position, accumulate gradients
            for k in range(K):
                grad_x_emb[:, k:k+L, :] += grad_x_col[:, :, :, k]

            # Backprop embedding lookup: accumulate gradients per byte value
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, xb.ravel(), grad_x_emb.reshape(-1, E))
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W_conv_flat.reshape(C_out, E, K), grad_b_conv, grad_W_lin, grad_b_lin]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic, d, E, K, C_out, C
    header = struct.pack("<6i", 0x434E4E31, d, E, K, C_out, C)
    out = header
    out += emb.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* CNN family inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: 1 byte class (0 or 1).
 * Weights format: magic(0x434E4E31), d, E, K, C_out, C; then float32 arrays:
 *   emb[256*E], W_conv[C_out*E*K], b_conv[C_out], W_lin[C_out*C], b_lin[C] */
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
    int d = hd[1], E = hd[2], K = hd[3], C_out = hd[4], C = hd[5];
    int L = d - K + 1;
    long expected = 24L + 4L * (256L * E + C_out * E * K + C_out + C_out * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W_conv = emb + 256L * E;
    const float *b_conv = W_conv + (long)C_out * E * K;
    const float *W_lin = b_conv + C_out;
    const float *b_lin = W_lin + (long)C_out * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float *x_emb = malloc(sizeof(float) * d * E);      // embedded input
    float *conv_out = malloc(sizeof(float) * L * C_out); // convolution output
    float *pool = malloc(sizeof(float) * C_out);       // max pooled
    float *logits = malloc(sizeof(float) * C);         // linear output

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * E;
            float *dst = x_emb + (long)j * E;
            for (int e_idx = 0; e_idx < E; e_idx++) dst[e_idx] = e[e_idx];
        }

        // Convolution + ReLU
        for (int c = 0; c < C_out; c++) {
            const float *wc = W_conv + (long)c * E * K;
            float bc = b_conv[c];
            for (int l = 0; l < L; l++) {
                float sum = bc;
                for (int e_idx = 0; e_idx < E; e_idx++) {
                    for (int kk = 0; kk < K; kk++) {
                        sum += x_emb[((long)(l + kk) * E + e_idx)] * wc[(long)e_idx * K + kk];
                    }
                }
                conv_out[(long)l * C_out + c] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pool
        for (int c = 0; c < C_out; c++) {
            float maxv = conv_out[c];
            for (int l = 1; l < L; l++) {
                float v = conv_out[(long)l * C_out + c];
                if (v > maxv) maxv = v;
            }
            pool[c] = maxv;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int u = 0; u < C_out; u++) sum += pool[u] * W_lin[(long)u * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_emb); free(conv_out); free(pool); free(logits);
    if (x) free(x);
    return 0;
}
```