```hypothesis
Family: label-emb-mlp. A two-layer MLP with per-position byte embeddings (E=64) and a ReLU hidden layer (H=128). Embeddings reduce input dimension from 4096 to 1024, enabling a wider hidden layer at lower inference cost (≈140k mults vs 266k for linear). The hidden layer captures cross-position interactions missing in linear models, which should improve accuracy on this character-level language task. If dev accuracy does not exceed label-linear (0.3375), the bottleneck embeddings likely discard too much information or the model underfits.
```

```python
"""label-emb-mlp: two-layer MLP with per-position embeddings for 16-byte context.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: 16 positions × 256 bytes → embedding E=64 → concat (1024) → ReLU hidden H=128 → output 65.
Adam lr=1e-3, L2=1e-4, batch=128, epochs=30. Exports flat binary: magic, d, E, H, C; embeddings[16][256][E]; W1[1024][H]; b1[H]; W2[H][C]; b2[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split conceptually)
E = 64          # embedding dimension per position
H = 128         # hidden layer size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 128
EPOCHS = 30
MAGIC = 0x454D424C  # "LBME" in little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embeddings: (d, 256, E)
    Emb = rng.normal(0, 0.01, size=(d, 256, E)).astype(np.float32)
    # W1: (d*E, H)
    W1 = rng.normal(0, math.sqrt(2.0 / (d * E)), size=(d * E, H)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    # W2: (H, C)
    W2 = rng.normal(0, math.sqrt(2.0 / H), size=(H, C)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [Emb, W1, b1, W2, b2]
    # Adam state: m, v for each param
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward: gather embeddings
            # emb: (B, d, E)
            emb = Emb[np.arange(d)[None, :], xb]   # shape (B, d, E)
            emb_flat = emb.reshape(B, d * E)       # (B, d*E)

            # Hidden layer
            hidden_pre = emb_flat @ W1 + b1        # (B, H)
            hidden = np.maximum(hidden_pre, 0)     # ReLU

            # Output logits
            logits = hidden @ W2 + b2              # (B, C)

            # Softmax cross-entropy loss gradient
            # Stable softmax
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B                # (B, C)

            # Backprop
            # grad_W2 = hidden.T @ grad_logits + L2 * W2
            grad_W2 = hidden.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)

            # grad_hidden = grad_logits @ W2.T
            grad_hidden = grad_logits @ W2.T       # (B, H)
            # ReLU derivative
            grad_hidden[hidden_pre <= 0] = 0.0

            # grad_W1 = emb_flat.T @ grad_hidden + L2 * W1
            grad_W1 = emb_flat.T @ grad_hidden + L2 * W1
            grad_b1 = grad_hidden.sum(axis=0)

            # grad_emb_flat = grad_hidden @ W1.T    # (B, d*E)
            grad_emb_flat = grad_hidden @ W1.T
            grad_emb = grad_emb_flat.reshape(B, d, E)   # (B, d, E)

            # Accumulate embedding gradients per position and byte value
            grad_Emb = np.zeros_like(Emb)
            for p in range(d):
                # xb[:, p] are the byte indices for position p, shape (B,)
                # grad_emb[:, p, :] are the gradients for those embeddings, shape (B, E)
                np.add.at(grad_Emb[p], xb[:, p], grad_emb[:, p, :])
            grad_Emb += L2 * Emb

            grads = [grad_Emb, grad_W1, grad_b1, grad_W2, grad_b2]

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights for export
    # Header: magic, d, E, H, C (5 int32)
    header = struct.pack("<5i", MAGIC, d, E, H, C)
    # Embeddings: d * 256 * E floats
    emb_bytes = Emb.astype("<f4").tobytes()
    # W1: (d*E) * H floats
    w1_bytes = W1.astype("<f4").tobytes()
    b1_bytes = b1.astype("<f4").tobytes()
    w2_bytes = W2.astype("<f4").tobytes()
    b2_bytes = b2.astype("<f4").tobytes()

    out = header + emb_bytes + w1_bytes + b1_bytes + w2_bytes + b2_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-emb-mlp inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte class index (0..64).
 * Weights format (little-endian):
 *   int32 magic (0x454D424C), d, E, H, C
 *   float32 Emb[d][256][E]
 *   float32 W1[d*E][H], b1[H]
 *   float32 W2[H][C], b2[C] */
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
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }

    // Expected weight size
    long expected = 20
        + (long)d * 256 * E * 4
        + (long)d * E * H * 4
        + (long)H * 4
        + (long)H * C * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    // Pointers into weight buffer
    float *ptr = (float *)(hd + 5);
    float *Emb = ptr; ptr += (long)d * 256 * E;
    float *W1 = ptr; ptr += (long)d * E * H;
    float *b1 = ptr; ptr += H;
    float *W2 = ptr; ptr += (long)H * C;
    float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Allocate working arrays
    float *hidden_pre = (float *)malloc(sizeof(float) * H);
    float *hidden = (float *)malloc(sizeof(float) * H);
    float *scores = (float *)malloc(sizeof(float) * C);
    if (!hidden_pre || !hidden || !scores) { fprintf(stderr, "malloc failed\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize hidden_pre with b1
        memcpy(hidden_pre, b1, H * sizeof(float));

        // Accumulate embedding contributions
        for (int p = 0; p < d; p++) {
            unsigned char byte_val = xi[p];
            const float *emb_vec = Emb + ((long)p * 256 + byte_val) * E;
            const float *W1_block = W1 + (long)p * E * H;
            for (int h = 0; h < H; h++) {
                float sum = 0.0f;
                for (int e = 0; e < E; e++) {
                    sum += emb_vec[e] * W1_block[(long)e * H + h];
                }
                hidden_pre[h] += sum;
            }
        }

        // ReLU
        for (int h = 0; h < H; h++) {
            hidden[h] = hidden_pre[h] > 0.0f ? hidden_pre[h] : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[(long)h * C + c];
            }
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```