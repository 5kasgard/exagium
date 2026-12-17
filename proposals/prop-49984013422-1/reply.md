```hypothesis
Family: label-conv1d (1D convolution + global average pooling). The 64-sample windows have local anomalies (spikes, level shifts, frequency changes) that a small 1D CNN can detect better than a linear model. The model uses a byte embedding (4 dims), 16 filters of width 3, ReLU, global average pooling, and a linear output. If dev accuracy does not exceed label-linear by at least 0.5% absolute, the hypothesis fails.
```

```python
"""label-conv1d: 1D convolutional family for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy+stdlib only.
Architecture: byte embedding (E=4) -> conv1d (F=16, K=3, padding same) -> ReLU -> global avg pool -> linear (C=2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights layout: magic 0x434F4E56, d, E, F, K, H, C; then float32 arrays:
embed[256*E], conv_w[F*K*E], conv_b[F], out_w[C*F], out_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
E = 4          # embedding dimension
F = 16         # number of filters
K = 3          # kernel size
H = 0          # no hidden layer after pooling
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
    d = X.shape[1]          # 64
    C = card["classes"]     # 2
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    embed = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (F, K, E)) * math.sqrt(6.0 / (K * E))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    out_w = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    out_b = np.zeros(C, np.float32)

    params = [embed, conv_w, conv_b, out_w, out_b]
    param_names = ["embed", "conv_w", "conv_b", "out_w", "out_b"]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute window indices for im2col (padding same: pad 1 on each side)
    # We'll extract windows of shape (n, d, K*E) on the fly in the loop.

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            bsize = xb.shape[0]

            # Forward
            # Embedding lookup: (b, d, E)
            emb_x = embed[xb]    # (b, d, E)
            # Pad for same convolution: (b, d+2, E)
            pad_emb = np.pad(emb_x, ((0,0),(1,1),(0,0)), mode='constant')
            # im2col: (b, d, K*E)
            windows = np.lib.stride_tricks.sliding_window_view(pad_emb, (K, E), axis=(1,2))
            windows = windows.reshape(bsize, d, K*E)  # (b, d, K*E)
            # Convolution: (b, d, F)
            conv_out = np.einsum('bdk,kfe->bdf', windows, conv_w.reshape(K*E, F)) + conv_b
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global average pooling: (b, F)
            pool = relu_out.mean(axis=1)
            # Output logits: (b, C)
            logits = pool @ out_w.T + out_b
            # Softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Loss gradient
            grad_logits = probs.copy()
            grad_logits[np.arange(bsize), yb] -= 1.0
            grad_logits /= bsize

            # Backward
            # Output layer
            grad_out_w = grad_logits.T @ pool + L2 * out_w
            grad_out_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ out_w  # (b, F)

            # Pooling gradient (average over d)
            grad_relu = grad_pool[:, None, :] / d  # (b, 1, F) -> broadcast to (b, d, F)
            # ReLU gradient
            grad_relu[relu_out <= 0] = 0

            # Convolution gradient
            grad_conv_w = np.einsum('bdk,bdf->kfe', windows, grad_relu).reshape(F, K, E) + L2 * conv_w
            grad_conv_b = grad_relu.sum(axis=(0,1))
            grad_windows = np.einsum('bdf,kfe->bdk', grad_relu, conv_w.reshape(K*E, F))  # (b, d, K*E)

            # Embedding gradient (scatter from windows)
            grad_pad_emb = np.zeros_like(pad_emb)
            # Each window contributes to K positions in pad_emb
            # We can use stride_tricks again to accumulate
            grad_windows_reshaped = grad_windows.reshape(bsize, d, K, E)
            for k in range(K):
                grad_pad_emb[:, k:k+d, :] += grad_windows_reshaped[:, :, k, :]
            # Remove padding
            grad_emb_x = grad_pad_emb[:, 1:-1, :]  # (b, d, E)

            # Embedding table gradient: accumulate per byte value
            grad_embed = np.zeros_like(embed)
            np.add.at(grad_embed, xb.ravel(), grad_emb_x.reshape(-1, E))
            grad_embed += L2 * embed

            grads = [grad_embed, grad_conv_w, grad_conv_b, grad_out_w, grad_out_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x434F4E56  # "CONV" in little-endian
    header = struct.pack("<7i", magic, d, E, F, K, H, C)
    body = (
        embed.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        out_w.astype("<f4").tobytes() +
        out_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic 0x434F4E56, d, E, F, K, H, C (int32 each), then float32 arrays:
 * embed[256*E], conv_w[F*K*E], conv_b[F], out_w[C*F], out_b[C]. */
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
    if (nw < 28 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], H = hd[5], C = hd[6];
    if (d != 64 || E != 4 || F != 16 || K != 3 || H != 0 || C != 2) {
        fprintf(stderr, "unexpected architecture parameters\n"); return 3;
    }
    size_t expected = 28
        + 256 * E * 4
        + F * K * E * 4
        + F * 4
        + C * F * 4
        + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 7);
    const float *conv_w = embed + 256 * E;
    const float *conv_b = conv_w + F * K * E;
    const float *out_w = conv_b + F;
    const float *out_b = out_w + C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float pool[16]; // F=16
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize pool to zero
        for (int f = 0; f < F; f++) pool[f] = 0.0f;

        // Convolution + ReLU + accumulate pool
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1; // padding same: kernel centered
                    if (idx >= 0 && idx < d) {
                        unsigned char byte_val = xi[idx];
                        const float *emb = embed + byte_val * E;
                        const float *w = conv_w + (f * K * E + kk * E);
                        for (int e = 0; e < E; e++) {
                            sum += emb[e] * w[e];
                        }
                    }
                }
                if (sum < 0) sum = 0.0f;
                pool[f] += sum;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) pool[f] /= d;

        // Output layer
        for (int c = 0; c < C; c++) {
            float val = out_b[c];
            for (int f = 0; f < F; f++) {
                val += pool[f] * out_w[c * F + f];
            }
            logits[c] = val;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```