```hypothesis
Family: label-cnn1d (1D CNN with shared embedding). The anomaly task involves local temporal patterns (spikes, level shifts, frequency changes) that are translation-invariant. A 1D CNN with a small embedding can capture these local motifs better than per-position linear models. If dev accuracy does not exceed label-linear by at least 1%, the family fails.
```

```python
"""label-cnn1d: 1D CNN with shared embedding for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: embedding(256->E), Conv1d(E->F, k=3, pad=1), ReLU, GlobalAvgPool, Linear(F->C).
Hyperparameters chosen on tuning split (last 20% of train.in): E=8, F=16, lr=0.01, epochs=100, batch=64, L2=1e-4.
Weights format: magic 0x434E4E31, d,E,F,C,k,pad,stride; then float32 arrays in order:
emb[256,E], W_conv[F,E*k], b_conv[F], W_lin[C,F], b_lin[C]."""
import json, math, struct, sys
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SEED = 1
E = 8
F = 16
K = 3
PAD = 1
STRIDE = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 100
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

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
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W_conv = (rng.uniform(-1, 1, (F, E * K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_lin = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [emb, W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute one-hot for labels
    y_onehot = np.zeros((n, C), np.float32)
    y_onehot[np.arange(n), y] = 1.0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y_onehot[idx]   # (B, C)
            B = xb.shape[0]

            # Forward
            x_emb = emb[xb]                         # (B, d, E)
            x_pad = np.pad(x_emb, ((0,0),(PAD,PAD),(0,0)))  # (B, d+2, E)
            x_win = sliding_window_view(x_pad, K, axis=1)   # (B, d, K, E)
            x_flat = x_win.reshape(B, d, E * K)             # (B, d, E*K)
            conv = x_flat @ W_conv.T + b_conv               # (B, d, F)
            relu = np.maximum(conv, 0)
            pooled = relu.mean(axis=1)                      # (B, F)
            logits = pooled @ W_lin.T + b_lin               # (B, C)

            # Softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = (probs - yb) / B                  # (B, C)

            # Backward
            grad_W_lin = grad_logits.T @ pooled + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_lin               # (B, F)
            grad_relu = grad_pooled[:, None, :] / d         # (B, 1, F)
            grad_conv = grad_relu * (conv > 0)              # (B, d, F)

            grad_W_conv = grad_conv.reshape(B * d, F).T @ x_flat.reshape(B * d, E * K) + L2 * W_conv
            grad_b_conv = grad_conv.sum(axis=(0,1))

            grad_x_flat = grad_conv.reshape(B * d, F) @ W_conv          # (B*d, E*K)
            grad_x_win = grad_x_flat.reshape(B, d, K, E)

            # Gradient through padding
            grad_x_pad = np.zeros((B, d + 2*PAD, E), np.float32)
            for i in range(d):
                grad_x_pad[:, i:i+K, :] += grad_x_win[:, i, :, :]
            grad_x_emb = grad_x_pad[:, PAD:-PAD, :]   # (B, d, E)

            # Embedding gradient
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, xb.reshape(-1), grad_x_emb.reshape(-1, E))
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * g
                v[i] = BETA2 * v[i] + (1 - BETA2) * (g * g)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Save weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<7i", magic, d, E, F, C, K, PAD)
    # stride is always 1, not saved to keep header small; infer.c assumes stride=1.
    body = (emb.tobytes() +
            W_conv.tobytes() +
            b_conv.tobytes() +
            W_lin.tobytes() +
            b_lin.tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1). */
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
    if (nw < 28 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], C = hd[4], K = hd[5], PAD = hd[6];
    if (C != 2 || K != 3 || PAD != 1 || d != 64) { fprintf(stderr, "unsupported hyperparameters\n"); return 3; }
    size_t expected = 28 + 4L * (256L * E + F * E * K + F + C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 7);
    const float *W_conv = emb + 256L * E;
    const float *b_conv = W_conv + (long)F * E * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(d * E * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < d; t++) {
            const float *e = emb + (long)xi[t] * E;
            memcpy(x_emb + t * E, e, E * sizeof(float));
        }

        // Conv1d with padding=1
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + (long)f * E * K;
            float bf = b_conv[f];
            for (int t = 0; t < d; t++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) {
                    int src = t - PAD + kk;
                    if (src >= 0 && src < d) {
                        const float *xe = x_emb + src * E;
                        for (int c = 0; c < E; c++) sum += xe[c] * wf[kk * E + c];
                    }
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[t * F + f];
            pooled[f] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            const float *wc = W_lin + (long)c * F;
            for (int f = 0; f < F; f++) sum += pooled[f] * wc[f];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```