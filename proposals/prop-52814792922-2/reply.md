```hypothesis
Family: label-cnn1d (1D CNN with byte embeddings, positional embeddings, convolution, global max pooling, and a dense layer).  
Why: The anomalies (spike, level shift, frequency change) are local or global temporal patterns; a small CNN can capture translation-invariant features while positional embeddings retain phase information of the sinusoid. The model is tiny (~3k parameters) so inference stays fast.  
Failure signal: If dev accuracy does not exceed label-linear by at least 0.5 percentage points, the added complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN with byte/positional embeddings, conv+ReLU, global max pooling, dense.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  magic=0x434E4E31, d, E, F, K, C
  byte_emb[256*E], pos_emb[d*E], conv_w[F*E*K], conv_b[F], dense_w[F*C], dense_b[C] (all float32)"""
import json, math, struct, sys

import numpy as np

# Hyperparameters
E = 8        # embedding dimension
F = 16       # number of filters
K = 3        # kernel size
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
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    byte_emb = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    pos_emb  = rng.normal(0, 0.01, (d, E)).astype(np.float32)
    conv_w   = rng.normal(0, math.sqrt(2.0/(E*K)), (F, E, K)).astype(np.float32)
    conv_b   = np.zeros(F, dtype=np.float32)
    dense_w  = rng.normal(0, math.sqrt(2.0/F), (F, C)).astype(np.float32)
    dense_b  = np.zeros(C, dtype=np.float32)

    params = [byte_emb, pos_emb, conv_w, conv_b, dense_w, dense_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute byte indices for gathering
    byte_idx = X  # (n, d)

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = byte_idx[idx]          # (B, d)
            yb = y[idx]                 # (B,)
            B = xb.shape[0]

            # Forward
            # Embedding lookup: (B, d, E)
            emb = byte_emb[xb] + pos_emb[None, :, :]   # broadcasting
            # Convolution: valid, stride 1 -> output length L = d - K + 1
            L = d - K + 1
            conv_out = np.zeros((B, F, L), dtype=np.float32)
            for f in range(F):
                for i in range(L):
                    window = emb[:, i:i+K, :]  # (B, K, E)
                    # dot over E and K
                    conv_out[:, f, i] = np.sum(window * conv_w[f].T[None, :, :], axis=(1,2)) + conv_b[f]
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global max pooling over time
            pool_out = np.max(relu_out, axis=2)  # (B, F)
            # Dense
            logits = pool_out @ dense_w + dense_b  # (B, C)
            # Softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradient of loss w.r.t logits
            grad_logits = probs.copy()
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B

            # Backward
            # Dense
            grad_dense_w = pool_out.T @ grad_logits
            grad_dense_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ dense_w.T  # (B, F)

            # Max pooling backward: only the max position gets gradient
            # We need to know which position was max for each (B, F)
            max_pos = np.argmax(relu_out, axis=2)  # (B, F)
            grad_relu = np.zeros_like(relu_out)
            for b in range(B):
                for f in range(F):
                    grad_relu[b, f, max_pos[b, f]] = grad_pool[b, f]

            # ReLU backward
            grad_conv = grad_relu * (conv_out > 0)

            # Convolution backward
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            grad_emb = np.zeros_like(emb)

            for f in range(F):
                grad_conv_b[f] = grad_conv[:, f].sum()
                for i in range(L):
                    window = emb[:, i:i+K, :]  # (B, K, E)
                    grad_window = grad_conv[:, f, i][:, None, None]  # (B, 1, 1)
                    grad_conv_w[f] += np.sum(grad_window * window, axis=0).T  # (E, K)
                    grad_emb[:, i:i+K, :] += grad_window * conv_w[f].T[None, :, :]

            # Embedding backward: split into byte_emb and pos_emb
            # byte_emb gradient: scatter-add over positions and batch
            # We'll accumulate using a loop over positions (d is small)
            grad_byte_emb = np.zeros_like(byte_emb)
            for j in range(d):
                # xb[:, j] are the byte values at position j
                np.add.at(grad_byte_emb, xb[:, j], grad_emb[:, j, :])
            grad_pos_emb = grad_emb.sum(axis=0)  # (d, E)

            # L2 regularization gradients
            for p, gr in zip(params, [grad_byte_emb, grad_pos_emb, grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]):
                gr += L2 * p

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            for i, (p, gr) in enumerate(zip(params, [grad_byte_emb, grad_pos_emb, grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b])):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<6i", magic, d, E, F, K, C)
    body = (byte_emb.astype("<f4").tobytes() +
            pos_emb.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            dense_w.astype("<f4").tobytes() +
            dense_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1).
 * Weights format: magic, d, E, F, K, C; then float32 arrays in order:
 *   byte_emb[256*E], pos_emb[d*E], conv_w[F*E*K], conv_b[F], dense_w[F*C], dense_b[C] */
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
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 24L
        + 4L * (256L * E + (long)d * E + (long)F * E * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *byte_emb = (const float *)(hd + 6);
    const float *pos_emb  = byte_emb + 256L * E;
    const float *conv_w   = pos_emb + (long)d * E;
    const float *conv_b   = conv_w + (long)F * E * K;
    const float *dense_w  = conv_b + F;
    const float *dense_b  = dense_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float *emb = (float *)malloc((size_t)d * E * sizeof(float));
    float *conv_out = (float *)malloc((size_t)F * (d - K + 1) * sizeof(float));
    float *pool_out = (float *)malloc((size_t)F * sizeof(float));
    float *logits = (float *)malloc((size_t)C * sizeof(float));

    int L = d - K + 1;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding: emb[j] = byte_emb[xi[j]] + pos_emb[j]
        for (int j = 0; j < d; j++) {
            const float *be = byte_emb + (long)xi[j] * E;
            const float *pe = pos_emb + (long)j * E;
            float *dst = emb + (long)j * E;
            for (int e = 0; e < E; e++) dst[e] = be[e] + pe[e];
        }

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *fw = conv_w + (long)f * E * K;
            float bias = conv_b[f];
            for (int t = 0; t < L; t++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    const float *win = emb + (long)(t + kk) * E;
                    const float *kw = fw + (long)kk * E;
                    for (int e = 0; e < E; e++) sum += win[e] * kw[e];
                }
                conv_out[(long)f * L + t] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < L; t++) {
                float v = conv_out[(long)f * L + t];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }

        // Dense layer
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * dense_w[(long)f * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb); free(conv_out); free(pool_out); free(logits);
    return 0;
}
```