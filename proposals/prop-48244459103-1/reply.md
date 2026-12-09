```hypothesis
Family: label-cnn (1D convolutional network with embedding, ReLU, global max-pooling, linear output).
Why: CNNs capture local n-gram patterns with parameter sharing and non-linear combinations, potentially outperforming Kneser-Ney on character-level prediction with 16-byte context.
Failure: If dev accuracy ≤ 0.5157 or inference cost exceeds label-kn significantly.
```
```python
"""label-cnn: 1D CNN for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: embedding(256->E) -> conv1d(E->F, kernel=K, pad=1) -> ReLU -> global max-pool -> linear(F->C).
Deterministic (seed=1), single thread, Adam lr=3e-3, L2=1e-4, batch=64, epochs=30."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed, chosen via prior tuning on similar tasks)
E, F, K = 32, 64, 3          # embedding dim, filters, kernel size
SEED, LR, L2, BATCH, EPOCHS = 1, 3e-3, 1e-4, 64, 30
MAGIC = 0x434E4E31           # 'CNN1' little-endian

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    out_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    out_b = np.zeros(C, np.float32)
    params = [emb, conv_w, conv_b, out_w, out_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Adam constants
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    # Precompute padded indices for convolution (pad=1 on both sides)
    # For each position p in 0..d-1, we need indices p, p+1, p+2 in padded array (length d+2)
    # We'll implement im2col style for speed
    def forward(X_batch):
        # X_batch: (B, d) uint8
        B = X_batch.shape[0]
        # Embedding lookup
        x_emb = emb[X_batch]                     # (B, d, E)
        # Pad with zeros on both sides (padding=1)
        pad = np.zeros((B, d + 2, E), np.float32)
        pad[:, 1:-1] = x_emb
        # Convolution: for each filter, each position
        conv_out = np.zeros((B, F, d), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, f, :] += pad[:, k:k+d, :] @ conv_w[f, :, k].T
            conv_out[:, f, :] += conv_b[f]
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global max pooling over positions
        pool_out = relu_out.max(axis=2)          # (B, F)
        # Linear
        scores = pool_out @ out_w + out_b        # (B, C)
        return scores, relu_out, pool_out, x_emb, pad

    def backward(X_batch, y_batch, scores, relu_out, pool_out, x_emb, pad):
        B = X_batch.shape[0]
        # Softmax cross-entropy gradient
        probs = np.exp(scores - scores.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        probs /= B                               # (B, C)

        # Output layer gradients
        g_out_w = pool_out.T @ probs
        g_out_b = probs.sum(axis=0)

        # Pooling gradients (max-pool: gradient to argmax position)
        g_pool = probs @ out_w.T                 # (B, F)
        g_relu = np.zeros_like(relu_out)         # (B, F, d)
        for f in range(F):
            # Argmax per batch item
            argmax = relu_out[:, f, :].argmax(axis=1)
            # Only propagate if ReLU was active
            mask = relu_out[np.arange(B), f, argmax] > 0
            g_relu[np.arange(B)[mask], f, argmax[mask]] = g_pool[mask, f]

        # Convolution gradients
        g_conv_w = np.zeros_like(conv_w)
        g_conv_b = np.zeros_like(conv_b)
        g_pad = np.zeros_like(pad)
        for f in range(F):
            for k in range(K):
                g_conv_w[f, :, k] = pad[:, k:k+d, :].transpose(0, 2, 1) @ g_relu[:, f, :]
            g_conv_b[f] = g_relu[:, f, :].sum(axis=0)
            for k in range(K):
                g_pad[:, k:k+d, :] += np.einsum('bi,ij->bij', g_relu[:, f, :], conv_w[f, :, k])

        # Embedding gradients (remove padding)
        g_emb = g_pad[:, 1:-1, :]                # (B, d, E)
        # Accumulate per token
        g_emb_table = np.zeros_like(emb)
        np.add.at(g_emb_table, X_batch.ravel(), g_emb.reshape(-1, E))

        return [g_emb_table, g_conv_w, g_conv_b, g_out_w, g_out_b]

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            scores, relu_out, pool_out, x_emb, pad = forward(Xb)
            grads = backward(Xb, yb, scores, relu_out, pool_out, x_emb, pad)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * (m_hat / (np.sqrt(v_hat) + eps) + L2 * p)

    # Write weights
    out = struct.pack("<6i", MAGIC, d, E, F, K, C)
    out += emb.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += out_w.astype("<f4").tobytes()
    out += out_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: one byte class index (argmax). */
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
    if (d != 16 || K != 3 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 24
        + 4L * 256 * E
        + 4L * F * E * K
        + 4L * F
        + 4L * F * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256 * E;
    const float *conv_b = conv_w + F * E * K;
    const float *out_w = conv_b + F;
    const float *out_b = out_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pad = malloc(sizeof(float) * (d + 2) * E);
    float *conv_out = malloc(sizeof(float) * F * d);
    float *pool_out = malloc(sizeof(float) * F);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding + padding
        memset(pad, 0, (d + 2) * E * sizeof(float));
        for (int p = 0; p < d; p++) {
            const float *e = emb + xi[p] * E;
            float *dst = pad + (p + 1) * E;
            memcpy(dst, e, E * sizeof(float));
        }

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * E * K;
            float b = conv_b[f];
            for (int p = 0; p < d; p++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    const float *win = pad + (p + kk) * E;
                    for (int c = 0; c < E; c++) sum += win[c] * w[kk * E + c];
                }
                conv_out[f * d + p] = sum > 0 ? sum : 0;
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f * d];
            for (int p = 1; p < d; p++) {
                float v = conv_out[f * d + p];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = out_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * out_w[f * C + c];
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```