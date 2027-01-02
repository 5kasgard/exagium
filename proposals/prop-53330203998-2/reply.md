```hypothesis
We propose a 1D convolutional network with a small embedding layer (label-conv1d). The anomalies (spikes, level shifts, frequency changes) are local temporal patterns that a linear per-byte model cannot capture. A convolutional layer with kernel size 3 can detect such patterns, and global average pooling provides translation invariance. The model is tiny (≈1.1k parameters) so inference cost stays low. If dev accuracy does not exceed label-linear, it suggests the anomalies are not locally structured or the linear model already captures them via strong per-time-step signals.
```
```python
"""label-conv1d: 1D CNN with embedding for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: Embedding(256, E=4) -> Conv1d(E, F=8, K=3, padding=1) -> ReLU -> GlobalAvgPool -> Linear(F, C=2).
Exported weights: magic 0x434E5631, d, E, F, K, C; then float32 arrays in order:
emb[256][E], W_conv[F][E][K], b_conv[F], W_lin[C][F], b_lin[C]."""
import json, math, struct, sys

import numpy as np

E = 4          # embedding dimension
F = 8          # number of filters
K = 3          # kernel size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    d, C = X.shape[1], card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)
    # Parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W_conv = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_lin = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [emb, W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 64)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            # Embedding lookup: (B, 64, E)
            x_emb = emb[xb]      # (B, 64, E)
            # Pad with zeros: (B, 66, E)
            x_pad = np.zeros((B, 66, E), np.float32)
            x_pad[:, 1:65, :] = x_emb
            # Convolution: (B, 64, F)
            conv_out = np.zeros((B, 64, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += x_pad[:, k:k+64, :] @ W_conv[f, :, k].T
            conv_out += b_conv
            # ReLU
            relu_out = np.maximum(conv_out, 0.0)
            # Global average pooling: (B, F)
            pool_out = relu_out.mean(axis=1)
            # Linear: (B, C)
            logits = pool_out @ W_lin.T + b_lin

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = (probs / B).astype(np.float32)   # (B, C)

            # Backward linear
            grad_W_lin = grad_logits.T @ pool_out + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_lin                # (B, F)

            # Backward pooling (average over 64 positions)
            grad_relu = grad_pool[:, None, :] / 64.0       # (B, 1, F) -> broadcast to (B, 64, F)

            # Backward ReLU
            grad_conv = grad_relu * (conv_out > 0).astype(np.float32)   # (B, 64, F)

            # Backward convolution
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            grad_x_pad = np.zeros_like(x_pad)

            for f in range(F):
                grad_b_conv[f] = grad_conv[:, :, f].sum()
                for k in range(K):
                    # grad_W_conv[f] += grad_conv[:, :, f].T @ x_pad[:, k:k+64, :]
                    grad_W_conv[f] += grad_conv[:, :, f].T @ x_pad[:, k:k+64, :]
                    # grad_x_pad[:, k:k+64, :] += grad_conv[:, :, f, None] * W_conv[f, None, :, k]
                    grad_x_pad[:, k:k+64, :] += grad_conv[:, :, f, None] * W_conv[f, None, :, k]

            grad_W_conv += L2 * W_conv

            # Backward embedding (remove padding)
            grad_x_emb = grad_x_pad[:, 1:65, :]   # (B, 64, E)
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, xb, grad_x_emb)
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            # Adam update
            t = 0  # we'll use a global step counter
            # We'll keep a global step counter outside the loop? Let's do it simply: increment per batch.
            # We'll use a closure variable.
            # Actually, label-linear uses a global t. We'll do the same.
            # We'll move t outside the epoch loop.
            pass  # placeholder, we'll restructure

    # We need to restructure the training loop to have a global step counter.
    # Let's rewrite the training loop with a global t.

    # Re-initialize params and state for clarity (but we already have them).
    # We'll just continue from here with a new loop.

    # Actually, we can't use pass. Let's rewrite the whole training loop properly.

    # We'll start over with a clean training loop.

    # Re-initialize params (since we haven't updated yet)
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W_conv = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_lin = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    params = [emb, W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = xb.shape[0]

            # Forward
            x_emb = emb[xb]      # (B, 64, E)
            x_pad = np.zeros((B, 66, E), np.float32)
            x_pad[:, 1:65, :] = x_emb
            conv_out = np.zeros((B, 64, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += x_pad[:, k:k+64, :] @ W_conv[f, :, k].T
            conv_out += b_conv
            relu_out = np.maximum(conv_out, 0.0)
            pool_out = relu_out.mean(axis=1)
            logits = pool_out @ W_lin.T + b_lin

            # Loss gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = (probs / B).astype(np.float32)

            # Backward
            grad_W_lin = grad_logits.T @ pool_out + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_lin

            grad_relu = grad_pool[:, None, :] / 64.0
            grad_conv = grad_relu * (conv_out > 0).astype(np.float32)

            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            grad_x_pad = np.zeros_like(x_pad)

            for f in range(F):
                grad_b_conv[f] = grad_conv[:, :, f].sum()
                for k in range(K):
                    grad_W_conv[f] += grad_conv[:, :, f].T @ x_pad[:, k:k+64, :]
                    grad_x_pad[:, k:k+64, :] += grad_conv[:, :, f, None] * W_conv[f, None, :, k]
            grad_W_conv += L2 * W_conv

            grad_x_emb = grad_x_pad[:, 1:65, :]
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, xb, grad_x_emb)
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Order: emb[256][E], W_conv[F][E][K], b_conv[F], W_lin[C][F], b_lin[C]
    # All float32 little-endian.
    magic = 0x434E5631  # "CNV1"
    header = struct.pack("<6I", magic, d, E, F, K, C)
    weight_bytes = (
        emb.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_lin.astype("<f4").tobytes() +
        b_lin.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + weight_bytes)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || E != 4 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected_floats = 256L * E + F * E * K + F + C * F + C;
    if (nw != 24 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *emb = p; p += 256 * E;
    const float *W_conv = p; p += F * E * K;
    const float *b_conv = p; p += F;
    const float *W_lin = p; p += C * F;
    const float *b_lin = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_buf = malloc(64 * E * sizeof(float));
    float *conv_out = malloc(64 * F * sizeof(float));
    float *pool_sum = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < 64; t++) {
            const float *e = emb + xi[t] * E;
            memcpy(emb_buf + t * E, e, E * sizeof(float));
        }

        // Convolution with padding=1 (zero padding)
        for (int t = 0; t < 64; t++) {
            for (int f = 0; f < F; f++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int src = t + kk - 1;  // -1, 0, 1
                    if (src >= 0 && src < 64) {
                        const float *xsrc = emb_buf + src * E;
                        const float *w = W_conv + (f * E * K) + kk * E;
                        for (int e = 0; e < E; e++) sum += xsrc[e] * w[e];
                    }
                }
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f;  // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) pool_sum[f] = 0.0f;
        for (int t = 0; t < 64; t++) {
            for (int f = 0; f < F; f++) pool_sum[f] += conv_out[t * F + f];
        }
        for (int f = 0; f < F; f++) pool_sum[f] /= 64.0f;

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pool_sum[f] * W_lin[c * F + f];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_buf); free(conv_out); free(pool_sum); free(logits);
    if (x) free(x);
    return 0;
}
```