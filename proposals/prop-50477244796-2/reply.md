```hypothesis
We propose a 1D CNN with learned byte embeddings (family "label-cnn1d"). The 64-sample quantized sinusoids have local temporal structure (spikes, level shifts, frequency changes) that a linear per-position model cannot capture efficiently. A small convolutional layer (kernel 3, 16 filters) over 8‑dim embeddings can detect these patterns with few parameters. If dev accuracy does not beat label-linear, the model is either too weak (underfitting) or the embeddings overfit the 4000 training windows.
```

```python
"""label-cnn1d: 1D CNN with byte embeddings for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy+stdlib only.
Architecture: embed(256->E) -> Conv1D(E->F, K=3, padding=1) -> ReLU -> GlobalAvgPool -> Linear(F->2).
Hyperparameters fixed: E=8, F=16, K=3. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights exported as float32: magic, d, E, F, K, C; then embed[256*E], conv_w[F*E*K], conv_b[F], lin_w[F*C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

E, F, K = 8, 16, 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
C = 2
MAGIC = 0x434E4E31  # 'CNN1' little-endian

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
    assert d == 64
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Use last 20% as validation for hyperparameter selection (here fixed), then train on all.
    val_split = n - n // 5
    X_tr, y_tr = X_bytes[:val_split], y[:val_split]
    X_val, y_val = X_bytes[val_split:], y[val_split:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    embed = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [embed, conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Xb, training=True):
        """Xb: (batch, d) uint8 -> logits (batch, C)"""
        bsz = Xb.shape[0]
        # Embedding lookup: (bsz, d, E)
        emb = embed[Xb]  # (bsz, d, E)
        # Conv1D with padding=1 (same length)
        # We'll implement as im2col for simplicity (small sizes)
        # Pad emb with zeros on both sides: (bsz, d+2, E)
        emb_pad = np.pad(emb, ((0,0),(1,1),(0,0)), mode='constant')
        # Create windows: (bsz, d, E*K)
        windows = np.lib.stride_tricks.sliding_window_view(emb_pad, (K, E), axis=(1,2)).reshape(bsz, d, E*K)
        # Conv: (bsz, d, F) = windows @ conv_w.reshape(E*K, F).T + conv_b
        conv_out = windows @ conv_w.reshape(E*K, F).T + conv_b  # (bsz, d, F)
        # ReLU
        conv_out = np.maximum(conv_out, 0)
        # Global average pooling over d
        pooled = conv_out.mean(axis=1)  # (bsz, F)
        # Linear
        logits = pooled @ lin_w + lin_b  # (bsz, C)
        return logits, (emb, windows, conv_out, pooled)

    def backward(logits, yb, cache):
        emb, windows, conv_out, pooled = cache
        bsz = logits.shape[0]
        # Softmax cross-entropy gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(bsz), yb] -= 1.0
        grad_logits = probs / bsz  # (bsz, C)

        # Linear grad
        grad_lin_w = pooled.T @ grad_logits  # (F, C)
        grad_lin_b = grad_logits.sum(axis=0)  # (C,)
        grad_pooled = grad_logits @ lin_w.T  # (bsz, F)

        # Pooling grad: divide by d
        grad_conv_out = grad_pooled[:, None, :] / d  # (bsz, 1, F) -> broadcast to (bsz, d, F)

        # ReLU grad
        grad_conv_out = grad_conv_out * (conv_out > 0)

        # Conv grad: windows (bsz, d, E*K), grad_conv_out (bsz, d, F)
        grad_conv_w = np.tensordot(windows, grad_conv_out, axes=([0,1],[0,1]))  # (E*K, F) -> transpose to (F, E*K)
        grad_conv_w = grad_conv_w.T.reshape(F, E, K)
        grad_conv_b = grad_conv_out.sum(axis=(0,1))  # (F,)
        grad_windows = grad_conv_out @ conv_w.reshape(E*K, F)  # (bsz, d, E*K)

        # Embedding grad: grad_windows reshaped to (bsz, d, K, E) -> accumulate to emb indices
        grad_emb = np.zeros_like(embed)
        grad_windows_reshaped = grad_windows.reshape(bsz, d, K, E)
        # For each position in window, add to corresponding embedding index
        # We'll use a loop over K (small) for simplicity
        for k in range(K):
            pos = k  # because padding=1, window at position j uses emb_pad[j:j+K] -> indices j+k
            # Xb[:, pos] gives the byte indices for this window offset
            np.add.at(grad_emb, Xb[:, pos], grad_windows_reshaped[:, :, k, :])
        # Note: Xb is not in cache; we need to pass it or recompute. We'll store Xb in cache.
        # Let's adjust: we'll store Xb in cache during forward.
        return [grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

    # We need Xb in backward, so modify forward to return Xb as well.
    # Let's redefine forward to return cache with Xb.
    def forward(Xb, training=True):
        bsz = Xb.shape[0]
        emb = embed[Xb]
        emb_pad = np.pad(emb, ((0,0),(1,1),(0,0)), mode='constant')
        windows = np.lib.stride_tricks.sliding_window_view(emb_pad, (K, E), axis=(1,2)).reshape(bsz, d, E*K)
        conv_out = windows @ conv_w.reshape(E*K, F).T + conv_b
        conv_out = np.maximum(conv_out, 0)
        pooled = conv_out.mean(axis=1)
        logits = pooled @ lin_w + lin_b
        return logits, (Xb, emb, windows, conv_out, pooled)

    def backward(logits, yb, cache):
        Xb, emb, windows, conv_out, pooled = cache
        bsz = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(bsz), yb] -= 1.0
        grad_logits = probs / bsz

        grad_lin_w = pooled.T @ grad_logits
        grad_lin_b = grad_logits.sum(axis=0)
        grad_pooled = grad_logits @ lin_w.T

        grad_conv_out = grad_pooled[:, None, :] / d
        grad_conv_out = grad_conv_out * (conv_out > 0)

        grad_conv_w = np.tensordot(windows, grad_conv_out, axes=([0,1],[0,1])).T.reshape(F, E, K)
        grad_conv_b = grad_conv_out.sum(axis=(0,1))
        grad_windows = grad_conv_out @ conv_w.reshape(E*K, F)
        grad_windows_reshaped = grad_windows.reshape(bsz, d, K, E)

        grad_emb = np.zeros_like(embed)
        for k in range(K):
            np.add.at(grad_emb, Xb[:, k], grad_windows_reshaped[:, :, k, :])

        return [grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_bytes[idx], y[idx]
            logits, cache = forward(Xb)
            grads = backward(logits, yb, cache)
            # Add L2 regularization gradients
            for i, (p, gr) in enumerate(zip(params, grads)):
                gr += L2 * p
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # After training, write weights.bin
    # Flatten in order: embed, conv_w, conv_b, lin_w, lin_b
    total_floats = 256*E + F*E*K + F + F*C + C
    expected_bytes = 6*4 + total_floats*4  # 6 int32 header + floats
    header = struct.pack("<6i", MAGIC, d, E, F, K, C)
    body = b"".join(p.astype("<f4").tobytes() for p in params)
    assert len(header) + len(body) == expected_bytes
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer.c: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1).
 * Weights format: magic(0x434E4E31), d, E, F, K, C (int32 each), then float32 arrays:
 * embed[256*E], conv_w[F*E*K], conv_b[F], lin_w[F*C], lin_b[C].
 * All little-endian. Validates file size exactly. */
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
    if (d != 64 || C != 2 || E != 8 || F != 16 || K != 3) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    long total_floats = 256L*E + F*E*K + F + F*C + C;
    if (nw != 24 + total_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 6);
    const float *conv_w = embed + 256*E;
    const float *conv_b = conv_w + F*E*K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *emb = (float *)malloc(d * E * sizeof(float));
    float *conv_out = (float *)malloc(d * F * sizeof(float));
    float *pooled = (float *)malloc(F * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));
    // For im2col we need a temporary window buffer of size E*K
    float *window = (float *)malloc(E * K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = embed + xi[j] * E;
            memcpy(emb + j * E, e, E * sizeof(float));
        }

        // Conv1D with padding=1 (same length)
        for (int j = 0; j < d; j++) {
            // Build window of K embeddings centered at j (with zero padding)
            for (int kk = 0; kk < K; kk++) {
                int idx = j + kk - 1;  // because padding=1, kernel indices -1,0,1
                if (idx >= 0 && idx < d) {
                    memcpy(window + kk * E, emb + idx * E, E * sizeof(float));
                } else {
                    memset(window + kk * E, 0, E * sizeof(float));
                }
            }
            // Compute dot product for each filter
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                const float *w = conv_w + f * E * K;
                for (int kk = 0; kk < K; kk++) {
                    for (int e = 0; e < E; e++) {
                        sum += window[kk * E + e] * w[kk * E + e];
                    }
                }
                conv_out[j * F + f] = sum > 0 ? sum : 0;  // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += conv_out[j * F + f];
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
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }

    free(emb); free(conv_out); free(pooled); free(logits); free(window);
    return 0;
}
```