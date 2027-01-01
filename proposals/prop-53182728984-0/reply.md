```hypothesis
Family: label-conv1d. A shared byte embedding (256×8) feeds a 1D convolution (16 filters, kernel 3) with global average pooling and a linear head. Anomalies (spikes, level shifts, frequency changes) are local temporal patterns that convolutions capture better than per-position linear models. The model has ~2.5k parameters (vs ~33k for label-linear) so inference should be faster. If dev accuracy does not exceed label-linear or if instructions/item are higher, the family fails its goal.
```

```python
"""label-conv1d: 1D convolution on shared byte embeddings for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: embedding(256,E) -> conv1d(F filters, kernel K, padding same) -> global avg pool -> linear(C).
Exported as float32: magic, d, E, F, K, C; embedding[256*E]; conv_w[F*K*E]; conv_b[F]; lin_w[F*C]; lin_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
E = 8          # embedding dimension
F = 16         # number of convolution filters
K = 3          # kernel size (odd)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 80    # fixed epochs on full training set

MAGIC = 0x434E5631  # 'CNV1' little-endian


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.normal(0, 1, (256, E)) * math.sqrt(2.0 / 256)).astype(np.float32)
    conv_w = (rng.normal(0, 1, (F, K, E)) * math.sqrt(2.0 / (K * E))).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    lin_w = (rng.normal(0, 1, (F, C)) * math.sqrt(2.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    # Precompute padded indices for convolution (same padding)
    pad = K // 2
    # For each output position p in 0..d-1, the input indices are p - pad + k for k in 0..K-1, clipped to 0..d-1
    conv_idx = np.zeros((d, K), dtype=np.int32)
    for p in range(d):
        for k in range(K):
            idx = p - pad + k
            conv_idx[p, k] = max(0, min(d - 1, idx))

    def forward(X_batch):
        # X_batch: (B, d) uint8
        B = X_batch.shape[0]
        # Embedding lookup: (B, d, E)
        x_emb = emb[X_batch]                     # (B, d, E)
        # Convolution: (B, d, F)
        conv_out = np.zeros((B, d, F), dtype=np.float32)
        for f in range(F):
            for k in range(K):
                # x_emb[:, conv_idx[:, k], :] -> (B, d, E)
                # conv_w[f, k, :] -> (E,)
                conv_out[:, :, f] += np.sum(x_emb[:, conv_idx[:, k], :] * conv_w[f, k], axis=2)
        conv_out += conv_b
        conv_out = np.maximum(conv_out, 0)       # ReLU
        # Global average pooling: (B, F)
        pooled = conv_out.mean(axis=1)
        # Linear: (B, C)
        logits = pooled @ lin_w + lin_b
        return logits, pooled, conv_out, x_emb

    def loss_grad(logits, y_batch):
        # logits: (B, C), y_batch: (B,)
        B = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        probs /= B
        loss = -np.log(np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1) / np.exp(logits).sum(axis=1))[np.arange(B), y_batch].mean()
        return loss, probs.astype(np.float32)

    def backward(grad_logits, pooled, conv_out, x_emb, X_batch):
        # grad_logits: (B, C)
        B = grad_logits.shape[0]
        # Linear gradients
        grad_lin_w = pooled.T @ grad_logits                       # (F, C)
        grad_lin_b = grad_logits.sum(axis=0)                      # (C,)
        grad_pooled = grad_logits @ lin_w.T                       # (B, F)
        # Pooling gradients (average over d)
        grad_conv_out = grad_pooled[:, None, :] / d               # (B, d, F)
        # ReLU gradient
        grad_conv_out[conv_out <= 0] = 0
        # Convolution gradients
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = grad_conv_out.sum(axis=(0, 1))              # (F,)
        grad_x_emb = np.zeros_like(x_emb)                         # (B, d, E)
        for f in range(F):
            for k in range(K):
                # grad_conv_w[f, k] += sum over batch and positions of grad_conv_out * x_emb
                grad_conv_w[f, k] += np.sum(grad_conv_out[:, :, f, None] * x_emb[:, conv_idx[:, k], :], axis=(0, 1))
                # grad_x_emb[:, conv_idx[:, k], :] += grad_conv_out[:, :, f, None] * conv_w[f, k]
                grad_x_emb[:, conv_idx[:, k], :] += grad_conv_out[:, :, f, None] * conv_w[f, k]
        # Embedding gradients: scatter add from grad_x_emb
        grad_emb = np.zeros_like(emb)
        np.add.at(grad_emb, X_batch, grad_x_emb)
        # L2 regularization
        grad_emb += L2 * emb
        grad_conv_w += L2 * conv_w
        grad_lin_w += L2 * lin_w
        return [grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            X_batch, y_batch = X[idx], y[idx]
            logits, pooled, conv_out, x_emb = forward(X_batch)
            loss, grad_logits = loss_grad(logits, y_batch)
            grads = backward(grad_logits, pooled, conv_out, x_emb, X_batch)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    # Order: magic, d, E, F, K, C (6 int32)
    header = struct.pack("<6i", MAGIC, d, E, F, K, C)
    # Flatten in order: embedding, conv_w, conv_b, lin_w, lin_b
    emb_f = emb.astype("<f4").tobytes()
    conv_w_f = conv_w.astype("<f4").tobytes()
    conv_b_f = conv_b.astype("<f4").tobytes()
    lin_w_f = lin_w.astype("<f4").tobytes()
    lin_b_f = lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + emb_f + conv_w_f + conv_b_f + lin_w_f + lin_b_f)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1).
 * Weights format: magic(0x434E5631), d, E, F, K, C (int32 each),
 * then float32 arrays: embedding[256*E], conv_w[F*K*E], conv_b[F], lin_w[F*C], lin_b[C]. */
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
    if (nw < 24 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (C != 2 || d != 64 || E != 8 || F != 16 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }

    // Expected weight size
    long expected = 24
        + 4L * (256 * E)        // embedding
        + 4L * (F * K * E)      // conv_w
        + 4L * F                // conv_b
        + 4L * (F * C)          // lin_w
        + 4L * C;               // lin_b
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256 * E;
    const float *conv_b = conv_w + F * K * E;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float *x_emb = malloc(d * E * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    int pad = K / 2;
    // Precompute convolution indices (same padding)
    int conv_idx[64][3];
    for (int p = 0; p < d; p++) {
        for (int k = 0; k < K; k++) {
            int idx = p - pad + k;
            if (idx < 0) idx = 0;
            else if (idx >= d) idx = d - 1;
            conv_idx[p][k] = idx;
        }
    }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int p = 0; p < d; p++) {
            const float *e = emb + xi[p] * E;
            memcpy(x_emb + p * E, e, E * sizeof(float));
        }

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            for (int p = 0; p < d; p++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = conv_idx[p][kk];
                    const float *w = conv_w + (f * K + kk) * E;
                    const float *in = x_emb + idx * E;
                    for (int e = 0; e < E; e++) sum += in[e] * w[e];
                }
                conv_out[p * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int p = 0; p < d; p++) sum += conv_out[p * F + f];
            pooled[f] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * lin_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }

    free(x_emb); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```