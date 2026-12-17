```hypothesis
We propose a 1D CNN family (label-cnn1d) with per-position byte embeddings, a single convolutional layer (kernel 5, 16 filters) with ReLU, global average pooling, and a linear classifier. This captures local temporal patterns (spikes, level shifts, frequency changes) better than the position-wise linear model while staying small (~0.5 MB) and fast. If dev accuracy does not exceed label-linear, the added complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN with byte embeddings for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
E = 8        # embedding size per position
K = 5        # convolution kernel size
F = 16       # number of filters
C = 2        # classes (0,1)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
VALID_FRAC = 0.2  # last 20% for validation (not used for final training, but for early stopping if desired)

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
    return probs / B  # (B, C)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # Split: last 20% for validation (tuning split)
    val_size = int(n * VALID_FRAC)
    train_size = n - val_size
    # We will train on all data after hyperparameter choice, but for reproducibility we just train on all.
    # (In practice we could use validation for early stopping, but we fix epochs.)
    # Shuffle with fixed seed
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(n)
    X_bytes = X_bytes[idx]
    y = y[idx]

    # Initialize parameters
    # embedding: (d, 256, E)
    emb = rng.normal(0, 1/math.sqrt(E), size=(d, 256, E)).astype(np.float32)
    # conv_weight: (F, E, K)
    conv_w = rng.normal(0, math.sqrt(2.0/(E*K)), size=(F, E, K)).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    # linear_weight: (F, C)
    lin_w = rng.normal(0, 1/math.sqrt(F), size=(F, C)).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute embedding lookups for all training data? Too large (n*d*E). Do per batch.
    for epoch in range(EPOCHS):
        order = rng.permutation(train_size)  # use all data for training
        for s in range(0, train_size, BATCH):
            batch_idx = order[s:s+BATCH]
            xb = X_bytes[batch_idx]  # (B, d)
            yb = y[batch_idx]
            B = len(yb)

            # Forward
            # Embedding lookup: (B, d, E)
            emb_lookup = emb[xb]  # numpy advanced indexing: (B, d, E)
            # Convolution: (B, d-K+1, F)
            conv_out = np.zeros((B, d - K + 1, F), dtype=np.float32)
            for f in range(F):
                for k in range(K):
                    # emb_lookup[:, k:k+d-K+1, :] shape (B, d-K+1, E)
                    # conv_w[f] shape (E, K)
                    conv_out[:, :, f] += np.einsum('bje,ek->bj', emb_lookup[:, k:k+d-K+1, :], conv_w[f, :, k])
            conv_out += conv_b
            # ReLU
            np.maximum(conv_out, 0, out=conv_out)
            # Global average pooling over time: (B, F)
            pooled = conv_out.mean(axis=1)
            # Linear
            logits = pooled @ lin_w + lin_b  # (B, C)

            # Loss gradient
            grad_logits = softmax_cross_entropy_grad(logits, yb)  # (B, C)

            # Backward
            # Linear gradients
            grad_lin_w = pooled.T @ grad_logits  # (F, C)
            grad_lin_b = grad_logits.sum(axis=0)  # (C,)
            grad_pooled = grad_logits @ lin_w.T  # (B, F)

            # Pooling gradient: divide by (d-K+1)
            grad_conv_out = grad_pooled[:, None, :] / (d - K + 1)  # (B, 1, F)
            # ReLU gradient
            grad_conv_out *= (conv_out > 0)

            # Convolution gradients
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv_out.sum(axis=(0,1))  # (F,)
            grad_emb_lookup = np.zeros_like(emb_lookup)  # (B, d, E)

            for f in range(F):
                for k in range(K):
                    # grad_conv_w[f, :, k] = sum_b,j grad_conv_out[b, j, f] * emb_lookup[b, j+k, :]
                    grad_conv_w[f, :, k] = np.einsum('bj,bje->e', grad_conv_out[:, 0, f], emb_lookup[:, k:k+d-K+1, :])
                    # grad_emb_lookup[:, k:k+d-K+1, :] += grad_conv_out[:, 0, f][:, None, None] * conv_w[f, :, k][None, None, :]
                    # Use broadcasting:
                    grad_emb_lookup[:, k:k+d-K+1, :] += (grad_conv_out[:, 0, f][:, None, None] * conv_w[f, :, k][None, None, :])

            # Embedding gradient: accumulate over positions
            # We need to scatter-add grad_emb_lookup into grad_emb of shape (d, 256, E)
            grad_emb = np.zeros_like(emb)
            # For each position j, for each byte value, accumulate gradients from examples where xb[:,j] == byte.
            # Since d=64 and 256 values, we can loop over positions and use bincount? But B is small, we can loop over batch.
            # Simpler: use np.add.at with indices.
            # Flatten batch and position dimensions:
            # grad_emb_lookup shape (B, d, E) -> (B*d, E)
            # xb shape (B, d) -> (B*d,)
            # We'll do for each position separately to avoid large temporary arrays.
            for j in range(d):
                bytes_j = xb[:, j]  # (B,)
                grads_j = grad_emb_lookup[:, j, :]  # (B, E)
                # Accumulate into grad_emb[j, bytes_j, :]
                np.add.at(grad_emb[j], bytes_j, grads_j)

            # Add L2 regularization gradients
            grad_emb += L2 * emb
            grad_conv_w += L2 * conv_w
            grad_lin_w += L2 * lin_w

            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # After training, save weights
    # Magic: 0x434E4E31 ('CNN1' little-endian)
    magic = 0x434E4E31
    header = struct.pack("<6i", magic, d, E, K, F, C)
    # Flatten arrays in order: emb, conv_w, conv_b, lin_w, lin_b
    # Ensure little-endian float32
    emb_bytes = emb.astype("<f4").tobytes()
    conv_w_bytes = conv_w.astype("<f4").tobytes()
    conv_b_bytes = conv_b.astype("<f4").tobytes()
    lin_w_bytes = lin_w.astype("<f4").tobytes()
    lin_b_bytes = lin_b.astype("<f4").tobytes()
    out = header + emb_bytes + conv_w_bytes + conv_b_bytes + lin_w_bytes + lin_b_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k>>8)&255, (k>>16)&255, (k>>24)&255};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], F = hd[4], C = hd[5];
    if (d != 64 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    // Expected weight size: header(24) + emb(d*256*E) + conv_w(F*E*K) + conv_b(F) + lin_w(F*C) + lin_b(C) floats *4
    long expected = 24 + 4L * ((long)d * 256 * E + (long)F * E * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + (long)d * 256 * E;
    const float *conv_b = conv_w + (long)F * E * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    long N = atol(argv[3]);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    long pos = 0;

    // Allocate buffers
    float *emb_lookup = malloc(d * E * sizeof(float));      // (d, E)
    float *conv_out = malloc((d - K + 1) * F * sizeof(float)); // (d-K+1, F)
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *src = emb + ((long)j * 256 + xi[j]) * E;
            float *dst = emb_lookup + j * E;
            memcpy(dst, src, E * sizeof(float));
        }

        // Convolution + ReLU
        int T = d - K + 1;
        for (int t = 0; t < T; t++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *e = emb_lookup + (t + kk) * E;
                    const float *w = conv_w + ((long)f * E + 0) * K + kk; // stride: conv_w[f, e, kk] = conv_w[(f*E + e)*K + kk]
                    for (int e = 0; e < E; e++) {
                        sum += e[e] * w[e * K];
                    }
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < T; t++) sum += conv_out[t * F + f];
            pooled[f] = sum / T;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * lin_w[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(emb_lookup);
    free(conv_out);
    free(pooled);
    free(logits);
    return 0;
}
```