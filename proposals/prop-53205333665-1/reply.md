```hypothesis
Family: label-conv1d – a 1D convolutional network on learned byte embeddings.
Why: The anomaly task injects local temporal patterns (spike, level shift, frequency change) into 64-step sinusoids. A linear model sums per-position embeddings, losing order information. A small 1D convolution (kernel=3, 32 filters) with global max pooling can detect these local motifs while staying tiny (~6k params).
Failure signal: If dev accuracy does not beat label-linear by ≥1 pp, the convolution adds no value for this task.
```

```python
"""label-conv1d: 1D CNN on byte embeddings for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: byte embedding (256×E) → 1D conv (K filters, kernel KW, stride 1, no padding) → ReLU → global max pool → linear (C=2).
Exported weights: magic 0x434E5631, d, E, KW, K, C; then float32 arrays in order:
  emb[256][E], conv_w[K][E][KW], conv_b[K], fc_w[K][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
E = 16          # embedding dimension
KW = 3          # kernel width
K = 32          # number of filters
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 50
VAL_FRAC = 0.2  # last 20% for validation (tuning), then train on all

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    n = X_bytes.shape[0]
    val_split = int(n * (1 - VAL_FRAC))
    # For final training we use all data; validation split only used for early stopping if desired.
    # We'll just train on all data for fixed epochs.

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = rng.normal(0, 0.1, (256, E)).astype(np.float32)
    conv_w = rng.normal(0, math.sqrt(2.0 / (E * KW)), (K, E, KW)).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / K), (K, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(X_idx):
        # X_idx: (batch, d) uint8
        batch = X_idx.shape[0]
        # Embedding lookup: (batch, d, E)
        x_emb = emb[X_idx]  # (batch, d, E)
        # Convolution: valid, stride 1
        L = d - KW + 1
        conv_out = np.zeros((batch, L, K), np.float32)
        for k in range(K):
            for i in range(L):
                # dot product over E x KW
                patch = x_emb[:, i:i+KW, :]  # (batch, KW, E)
                # einsum: batch, KW, E * E, KW -> batch
                conv_out[:, i, k] = np.sum(patch * conv_w[k].T, axis=(1,2)) + conv_b[k]
        # ReLU
        conv_out = np.maximum(conv_out, 0)
        # Global max pool over time
        pooled = np.max(conv_out, axis=1)  # (batch, K)
        # Linear
        logits = pooled @ fc_w + fc_b  # (batch, C)
        return logits, pooled, conv_out, x_emb

    def loss_grad(logits, y):
        # Cross-entropy gradient
        batch = logits.shape[0]
        max_logits = np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        probs[np.arange(batch), y] -= 1.0
        probs /= batch
        return probs  # dL/dlogits

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            X_batch = X_bytes[idx]
            y_batch = y[idx]
            logits, pooled, conv_out, x_emb = forward(X_batch)
            grad_logits = loss_grad(logits, y_batch)  # (batch, C)

            # Gradients
            grad_fc_w = pooled.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)

            # Backprop through max pooling
            grad_pooled = grad_logits @ fc_w.T  # (batch, K)
            # Max pool gradient: route to the max positions
            grad_conv_out = np.zeros_like(conv_out)
            # For each batch and filter, find max positions (if multiple, split? we'll pick first)
            max_pos = np.argmax(conv_out, axis=1)  # (batch, K)
            for b in range(grad_pooled.shape[0]):
                for k in range(K):
                    grad_conv_out[b, max_pos[b, k], k] = grad_pooled[b, k]

            # ReLU gradient
            grad_conv_out[conv_out <= 0] = 0

            # Convolution gradients
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for k in range(K):
                grad_conv_b[k] = grad_conv_out[:, :, k].sum()
                for i in range(d - KW + 1):
                    patch = x_emb[:, i:i+KW, :]  # (batch, KW, E)
                    # grad_conv_out[:, i, k] is (batch,)
                    # We need to accumulate over batch: patch * grad[:, None, None]
                    g = grad_conv_out[:, i, k]  # (batch,)
                    grad_conv_w[k] += np.sum(patch * g[:, None, None], axis=0).T  # (E, KW)
                    # Note: conv_w[k] is (E, KW), grad_conv_w[k] same shape.

            # Embedding gradients
            grad_emb = np.zeros_like(emb)
            for k in range(K):
                for i in range(d - KW + 1):
                    g = grad_conv_out[:, i, k]  # (batch,)
                    # For each position in kernel
                    for kw in range(KW):
                        pos = i + kw
                        bytes_at_pos = X_batch[:, pos]  # (batch,)
                        # grad_emb[bytes_at_pos, :] += g[:, None] * conv_w[k, :, kw]
                        # Vectorized:
                        for e in range(E):
                            np.add.at(grad_emb[:, e], bytes_at_pos, g * conv_w[k, e, kw])

            grad_emb += L2 * emb  # L2 on embeddings? Usually not, but okay.

            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # After training, write weights
    magic = 0x434E5631  # 'CNV1'
    header = struct.pack("<5i", magic, d, E, KW, K, C)
    # Flatten arrays in order
    out_bytes = header
    out_bytes += emb.astype("<f4").tobytes()
    out_bytes += conv_w.astype("<f4").tobytes()
    out_bytes += conv_b.astype("<f4").tobytes()
    out_bytes += fc_w.astype("<f4").tobytes()
    out_bytes += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out_bytes)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], KW = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || C != 2 || E <= 0 || K <= 0 || KW <= 0 || KW > d) { fprintf(stderr, "bad dims\n"); return 3; }
    int L = d - KW + 1;
    size_t expected = 20
        + 256L * E
        + (long)K * E * KW
        + K
        + (long)K * C
        + C;
    expected *= sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld, expect %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *conv_w = p; p += (long)K * E * KW;
    const float *conv_b = p; p += K;
    const float *fc_w = p; p += (long)K * C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Allocate buffers
    float *x_emb = malloc(d * E * sizeof(float));
    float *conv_out = malloc(L * K * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = emb + xi[j] * E;
            memcpy(x_emb + j * E, e, E * sizeof(float));
        }

        // Convolution + ReLU
        for (int l = 0; l < L; l++) {
            for (int f = 0; f < K; f++) {
                float sum = conv_b[f];
                for (int kw = 0; kw < KW; kw++) {
                    const float *patch = x_emb + (l + kw) * E;
                    const float *w = conv_w + (f * E + 0) * KW + kw; // stride: conv_w[f][e][kw]
                    for (int e = 0; e < E; e++) {
                        sum += patch[e] * w[e * KW];
                    }
                }
                conv_out[l * K + f] = sum > 0 ? sum : 0;
            }
        }

        // Global max pooling
        for (int f = 0; f < K; f++) {
            float maxv = -INFINITY;
            for (int l = 0; l < L; l++) {
                float v = conv_out[l * K + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < K; f++) {
                sum += pooled[f] * fc_w[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_emb); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```