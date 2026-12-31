```hypothesis
Family: label-cnn1d (1D convolutional network on per-byte embeddings).
Why: The anomaly patterns (spike, level shift, frequency change) are local temporal phenomena; a small 1D CNN with kernel size 3 can detect them better than position-independent linear models. Embedding each byte (256 values) into 8 dimensions captures non-linear quantization effects. Global max pooling gives translation invariance for spike position. The model has ~2.5K parameters, so it trains fast and infers in ~25k FLOPs/item.
Failure signal: If dev accuracy does not exceed label-linear by at least 1%, the added complexity doesn't help.
```

```python
"""1D CNN family for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: byte embedding (256xE) -> 1D conv (F filters, kernel K, padding=1, ReLU)
-> global max pooling -> linear (C classes). Adam, L2, deterministic."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
E = 8          # embedding dimension
F = 16         # number of conv filters
K = 3          # kernel size
C = 2          # classes (from card)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
PAD = 1        # padding = (K-1)//2 = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding: 256 x E
    W_emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # Conv weight: F x E x K
    W_conv = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    b_conv = np.zeros(F, dtype=np.float32)
    # Linear: F x C
    W_lin = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    params = [W_emb, W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute one-hot for y
    y_onehot = np.zeros((n, C), dtype=np.float32)
    y_onehot[np.arange(n), y] = 1.0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 64)
            yb = y_onehot[idx]   # (B, C)
            B = xb.shape[0]

            # Forward
            # Embedding lookup: (B, 64, E)
            emb = W_emb[xb]
            # Pad time dimension: (B, 66, E)
            padded = np.pad(emb, ((0,0),(PAD,PAD),(0,0)), mode='constant')
            # Sliding windows: (B, 64, K, E)
            windows = np.lib.stride_tricks.sliding_window_view(padded, window_shape=(K,), axis=1)
            # Convolution: (B, 64, F)
            conv = np.einsum('btke,fek->btf', windows, W_conv) + b_conv
            relu = np.maximum(conv, 0)
            # Global max pooling + argmax
            pool = np.max(relu, axis=1)                 # (B, F)
            argmax = np.argmax(relu, axis=1)            # (B, F)
            # Linear logits
            logits = pool @ W_lin + b_lin               # (B, C)

            # Softmax cross-entropy loss
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradient of loss w.r.t logits
            dlogits = (probs - yb) / B                  # (B, C)

            # Backprop linear
            dW_lin = pool.T @ dlogits                   # (F, C)
            db_lin = np.sum(dlogits, axis=0)            # (C)
            dpool = dlogits @ W_lin.T                   # (B, F)

            # Backprop max pooling
            drelu = np.zeros_like(relu)
            b_idx = np.arange(B)[:, None]
            f_idx = np.arange(F)[None, :]
            drelu[b_idx, argmax, f_idx] = dpool

            # Backprop ReLU
            dconv = drelu * (conv > 0)

            # Backprop conv bias
            db_conv = np.sum(dconv, axis=(0,1))         # (F)

            # Backprop conv weight
            dW_conv = np.einsum('btf,btke->fek', dconv, windows)  # (F, E, K)

            # Backprop to padded input (transposed convolution)
            dpadded = np.zeros_like(padded)
            for k in range(K):
                # dconv[:, :, f] * W_conv[f, e, k] summed over f
                dpadded[:, k:k+64, :] += np.einsum('btf,fek->bte', dconv, W_conv[:, :, k])
            # Remove padding
            demb = dpadded[:, PAD:PAD+64, :]            # (B, 64, E)

            # Backprop embedding
            dW_emb = np.zeros_like(W_emb)
            np.add.at(dW_emb, xb, demb)

            # Add L2 regularization gradients
            dW_emb += L2 * W_emb
            dW_conv += L2 * W_conv
            dW_lin += L2 * W_lin

            grads = [dW_emb, dW_conv, db_conv, dW_lin, db_lin]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic: 0x434E4E31 ('CNN1')
    # Int32: d=64, E, F, K, C
    # Floats: W_emb (256*E), W_conv (F*E*K), b_conv (F), W_lin (F*C), b_lin (C)
    header = struct.pack("<6i", 0x434E4E31, 64, E, F, K, C)
    blob = header
    blob += W_emb.astype("<f4").tobytes()
    blob += W_conv.astype("<f4").tobytes()
    blob += b_conv.astype("<f4").tobytes()
    blob += W_lin.astype("<f4").tobytes()
    blob += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* 1D CNN inference for label-cnn1d: ./infer weights.bin in.rec N
 * Each input record is 64 bytes; output is one byte (class 0 or 1). */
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
    if (d != 64 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected_floats = 256L * E + (long)F * E * K + F + (long)F * C + C;
    if (nw != 24 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_emb = (const float *)(hd + 6);
    const float *W_conv = W_emb + 256 * E;
    const float *b_conv = W_conv + (long)F * E * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(sizeof(float) * 64 * E);
    float *conv_out = malloc(sizeof(float) * 64 * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < 64; t++) {
            const float *src = W_emb + xi[t] * E;
            float *dst = emb + t * E;
            for (int e = 0; e < E; e++) dst[e] = src[e];
        }

        // Convolution with padding=1 (zero)
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * E * K;
            for (int t = 0; t < 64; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int tp = t + kk - 1; // padding=1
                    if (tp >= 0 && tp < 64) {
                        const float *ein = emb + tp * E;
                        for (int e = 0; e < E; e++) sum += ein[e] * wf[e * K + kk];
                    }
                }
                // ReLU
                conv_out[t * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = -INFINITY;
            for (int t = 0; t < 64; t++) {
                float v = conv_out[t * F + f];
                if (v > maxv) maxv = v;
            }
            pool[f] = maxv;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pool[f] * W_lin[f * C + c];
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