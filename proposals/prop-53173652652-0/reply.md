```hypothesis
Family: label-conv1d – a tiny 1D CNN with byte embeddings, kernel size 3, 16 filters, global max-pooling, and a linear head.
Why it should work: The anomalies are temporal patterns (spikes, level shifts, frequency changes) that a per-byte linear model cannot capture. A small convolutional layer learns local time-invariant detectors for these patterns while staying extremely lightweight (≈2.5k parameters). Inference is a few hundred FLOPs per window.
Failure signal: If dev accuracy does not exceed label-linear by at least 0.5% or if instructions per item exceed 2× label-linear, the family is not justified for this task.
```

```python
"""label-conv1d: 1D CNN with byte embeddings for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: Embedding(256→8) → Conv1D(8→16, kernel=3, pad=1) → ReLU → GlobalMaxPool → Linear(16→2).
Exported as float32 little-endian: magic 0x434E4E31, d, D, F, K, C, then E[256*D], W_conv[F*K*D], b_conv[F], W_fc[F*C], b_fc[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
D = 8          # embedding dimension
F = 16         # number of conv filters
K = 3          # kernel size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x434E4E31  # "CNN1" in little-endian ASCII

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
    # Embedding
    E = (rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # Conv weights: (F, K, D)
    W_conv = (rng.uniform(-1, 1, (F, K, D)) * math.sqrt(6.0 / (K * D))).astype(np.float32)
    b_conv = np.zeros(F, dtype=np.float32)
    # FC weights: (F, C)
    W_fc = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_fc = np.zeros(C, dtype=np.float32)

    params = [E, W_conv, b_conv, W_fc, b_fc]
    shapes = [p.shape for p in params]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W_conv_flat = W_conv.reshape(F, -1)  # (F, K*D)

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            # Embedding lookup: (B, d, D)
            emb = E[xb]          # (B, d, D)
            # Conv1D with padding=1
            # Pad time dimension
            emb_pad = np.pad(emb, ((0,0),(1,1),(0,0)), mode='constant')  # (B, d+2, D)
            conv_out = np.zeros((B, d, F), dtype=np.float32)
            for i in range(d):
                window = emb_pad[:, i:i+K, :].reshape(B, -1)  # (B, K*D)
                conv_out[:, i, :] = window @ W_conv_flat.T + b_conv
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global max pooling over time
            pool_out = relu_out.max(axis=1)  # (B, F)
            # Linear
            logits = pool_out @ W_fc + b_fc  # (B, C)

            # Softmax cross-entropy loss and gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradient of loss w.r.t logits
            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B

            # Backward
            # FC
            grad_W_fc = pool_out.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_fc.T  # (B, F)

            # Max pooling backward: route gradient to max positions
            grad_relu = np.zeros_like(relu_out)
            # Find argmax per sample per filter
            max_idx = relu_out.argmax(axis=1)  # (B, F)
            for b in range(B):
                for f in range(F):
                    grad_relu[b, max_idx[b, f], f] = grad_pool[b, f]

            # ReLU backward
            grad_conv = grad_relu * (conv_out > 0)

            # Conv backward
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = grad_conv.sum(axis=(0,1))  # (F,)
            grad_emb_pad = np.zeros_like(emb_pad)
            for i in range(d):
                window = emb_pad[:, i:i+K, :]  # (B, K, D)
                # grad_W_conv[f] += sum_b grad_conv[b,i,f] * window[b]
                # Vectorized: for each filter, accumulate outer product
                # grad_conv[:, i, :] is (B, F), window is (B, K, D)
                # We want (F, K, D) += sum_b grad_conv[b,i,f] * window[b,:,:]
                # Use einsum: 'bf,bkd->fkd'
                grad_W_conv += np.einsum('bf,bkd->fkd', grad_conv[:, i, :], window)
                # Gradient w.r.t window
                # grad_window[b,k,d] = sum_f grad_conv[b,i,f] * W_conv[f,k,d]
                grad_window = grad_conv[:, i, :] @ W_conv_flat  # (B, K*D)
                grad_window = grad_window.reshape(B, K, D)
                grad_emb_pad[:, i:i+K, :] += grad_window

            # Remove padding
            grad_emb = grad_emb_pad[:, 1:-1, :]  # (B, d, D)

            # Embedding backward: accumulate gradients per byte value
            grad_E = np.zeros_like(E)
            np.add.at(grad_E, xb.reshape(-1), grad_emb.reshape(-1, D))
            grad_E += L2 * E

            # Collect gradients
            grads = [grad_E, grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Order: E, W_conv, b_conv, W_fc, b_fc
    header = struct.pack("<6i", MAGIC, d, D, F, K, C)
    body = (
        E.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_fc.astype("<f4").tobytes() +
        b_fc.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class index (0 or 1).
 * Weights format: magic 0x434E4E31, int32 d,D,F,K,C, then float32 arrays:
 *   E[256*D], W_conv[F*K*D], b_conv[F], W_fc[F*C], b_fc[C] (all little-endian). */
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
    int d = hd[1], D = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || D != 8 || F != 16 || K != 3 || C != 2) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    long expected = 24
        + 4L * (256L * D)
        + 4L * (F * K * D)
        + 4L * F
        + 4L * (F * C)
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *E = p; p += 256 * D;
    const float *W_conv = p; p += F * K * D;
    const float *b_conv = p; p += F;
    const float *W_fc = p; p += F * C;
    const float *b_fc = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers (stack allocated, small)
    float emb[64][8];
    float conv_out[64][16];
    float pool_out[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < d; t++) {
            const float *e = E + xi[t] * D;
            for (int j = 0; j < D; j++) emb[t][j] = e[j];
        }

        // Conv1D with padding=1
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int pos = t + kk - 1; // padding=1
                    if (pos >= 0 && pos < d) {
                        const float *w = W_conv + (f * K + kk) * D;
                        for (int j = 0; j < D; j++) sum += emb[pos][j] * w[j];
                    }
                }
                conv_out[t][f] = sum;
            }
        }

        // ReLU + global max pooling
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t][f];
                if (v < 0) v = 0;
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * W_fc[f * C + c];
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