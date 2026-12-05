```hypothesis
Family: label-cnn (1D CNN with embeddings and max-pooling).  
Why: Character-level language modeling benefits from local pattern detection (n-grams) with weight sharing across positions. A small CNN learns position-invariant features, max-pooling aggregates the most salient patterns, and the final linear layer maps to 65 classes. This architecture is more expressive than linear models and more parameter-efficient than Kneser-Ney for fixed context length.  
Failure signal: If dev accuracy ≤ 0.5157, it suggests that explicit discounting and variable-length history handling (as in Kneser-Ney) are crucial for this task and cannot be fully captured by a fixed-window CNN.
```

```python
"""label-cnn: 1D CNN with embeddings for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: Embedding(256, E) -> Conv1d(kernel=3, F filters, pad=1) -> ReLU -> GlobalMaxPool -> Linear(C).
Exported as float32: magic, d, E, F, K, C; embeddings[256,E]; conv_w[F,E,K]; conv_b[F]; fc_w[F,C]; fc_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
E = 16          # embedding dimension
F = 32          # number of filters
K = 3           # kernel size (odd)
LR = 1e-3
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
SEED = 1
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
    assert d == 16
    assert all(t == "categorical" for t in card["input"]["types"])

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    W_emb = rng.uniform(-0.1, 0.1, (256, E)).astype(np.float32)
    W_conv = rng.uniform(-0.1, 0.1, (F, E, K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_fc = rng.uniform(-0.1, 0.1, (F, C)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_emb, W_conv, b_conv, W_fc, b_fc]
    ms = [np.zeros_like(p) for p in params]
    vs = [np.zeros_like(p) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            emb = W_emb[xb]                     # (B, d, E)
            pad = np.pad(emb, ((0,0),(1,1),(0,0)), mode='constant')  # (B, d+2, E)
            # sliding windows: (B, d, K, E)
            windows = np.lib.stride_tricks.sliding_window_view(pad, (K, E), axis=(1,2))
            windows = windows.reshape(B, d, K*E)               # (B, d, K*E)
            W_conv_flat = W_conv.reshape(F, K*E)               # (F, K*E)
            conv = windows @ W_conv_flat.T + b_conv             # (B, d, F)
            relu = np.maximum(conv, 0)
            pool = np.max(relu, axis=1)                        # (B, F)
            logits = pool @ W_fc.T + b_fc                       # (B, C)

            # Softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B                             # (B, C)

            # Backward
            grad_W_fc = grad_logits.T @ pool                    # (C, F) -> (F, C)
            grad_b_fc = grad_logits.sum(axis=0)                 # (C,)
            grad_pool = grad_logits @ W_fc                      # (B, F)

            # Max-pooling backward: only max position gets gradient
            max_pos = np.argmax(relu, axis=1)                   # (B, F)
            grad_relu = np.zeros_like(relu)
            for f in range(F):
                grad_relu[np.arange(B), max_pos[:, f], f] = grad_pool[:, f]

            grad_conv = grad_relu * (conv > 0)                  # (B, d, F)

            # Convolution backward
            grad_W_conv_flat = grad_conv.transpose(2, 0, 1).reshape(F, -1) @ windows.reshape(-1, K*E)  # (F, K*E)
            grad_W_conv = grad_W_conv_flat.reshape(F, E, K)
            grad_b_conv = grad_conv.sum(axis=(0,1))             # (F,)
            grad_windows = grad_conv @ W_conv_flat              # (B, d, K*E)
            grad_windows = grad_windows.reshape(B, d, K, E)

            # Embedding backward (via padded input)
            grad_pad = np.zeros((B, d+2, E), np.float32)
            for k in range(K):
                grad_pad[:, k:k+d, :] += grad_windows[:, :, k, :]
            grad_emb = grad_pad[:, 1:-1, :]                     # (B, d, E)

            grad_W_emb = np.zeros_like(W_emb)
            np.add.at(grad_W_emb, xb.reshape(-1), grad_emb.reshape(-1, E))

            grads = [grad_W_emb, grad_W_conv, grad_b_conv, grad_W_fc.T, grad_b_fc]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                ms[i] = BETA1 * ms[i] + (1 - BETA1) * g
                vs[i] = BETA2 * vs[i] + (1 - BETA2) * (g * g)
                m_hat = ms[i] / (1 - BETA1 ** t)
                v_hat = vs[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Save weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<6i", magic, d, E, F, K, C)
    out = header
    out += W_emb.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte (class index). */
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
    if (d != 16 || K != 3 || C < 1 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 24
        + 4L * 256 * E
        + 4L * F * E * K
        + 4L * F
        + 4L * F * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *W_emb = p; p += 256 * E;
    const float *W_conv = p; p += F * E * K;
    const float *b_conv = p; p += F;
    const float *W_fc = p; p += F * C;
    const float *b_fc = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb = malloc(d * E * sizeof(float));
    float *pad = malloc((d + 2) * E * sizeof(float));
    float *conv = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *src = W_emb + xi[j] * E;
            memcpy(emb + j * E, src, E * sizeof(float));
        }

        // Pad with zeros (left and right)
        memset(pad, 0, (d + 2) * E * sizeof(float));
        memcpy(pad + E, emb, d * E * sizeof(float));

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *w = W_conv + (f * E * K) + kk * E;
                    const float *in = pad + (j + kk) * E;
                    for (int e = 0; e < E; e++) sum += in[e] * w[e];
                }
                conv[j * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float m = conv[f];
            for (int j = 1; j < d; j++) {
                float v = conv[j * F + f];
                if (v > m) m = v;
            }
            pool[f] = m;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pool[f] * W_fc[f * C + c];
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