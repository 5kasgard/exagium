```hypothesis
Family: label-emb-mlp (per-position byte embeddings + two-layer MLP).
Why: The linear model uses one-hot vectors (4096 dimensions) which cannot capture interactions between positions. Embeddings reduce dimensionality (16*64=1024) and allow a hidden layer (128 units) to model position interactions and non-linearities, while keeping parameter count similar (~200k). This should improve accuracy over label-linear (0.3375) with only modest inference cost increase.
Failure: If dev accuracy does not exceed 0.34 or inference cost exceeds 2x label-linear, the trade-off is not worthwhile.
```

```python
"""label-emb-mlp: per-position byte embeddings + one ReLU hidden layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exported weights format (little-endian):
  int32 magic=0x454D4231 ("EMB1"), d, E, H, C
  float32 emb[d][256][E]       (d=16 positions, 256 byte values, E embedding dim)
  float32 W1[d*E][H], b1[H]    (hidden layer)
  float32 W2[H][C], b2[C]      (output layer)
"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
E = 64          # embedding dimension per position
H = 128         # hidden layer size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 256
MAX_EPOCHS = 30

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
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize embeddings: (d, 256, E)
    emb = rng.normal(0, 0.01, (d, 256, E)).astype(np.float32)
    # Hidden layer: (d*E, H)
    W1 = rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # Output layer: (H, C)
    W2 = rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def softmax_cross_entropy_grad(logits, labels):
        # logits: (batch, C), labels: (batch,)
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(labels)), labels] -= 1.0
        return probs / len(labels)  # (batch, C)

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]      # (batch, d)
            yb = y[idx]      # (batch,)

            # Embedding lookup: (batch, d, E)
            emb_x = emb[np.arange(d)[None, :], xb]   # (batch, d, E)
            flat = emb_x.reshape(len(xb), d * E)     # (batch, d*E)

            # Hidden layer
            h_pre = flat @ W1 + b1                   # (batch, H)
            h = np.maximum(h_pre, 0)                 # ReLU

            # Output layer
            logits = h @ W2 + b2                     # (batch, C)

            # Gradients
            g_out = softmax_cross_entropy_grad(logits, yb)   # (batch, C)

            # Output layer gradients
            grad_W2 = h.T @ g_out + L2 * W2
            grad_b2 = g_out.sum(axis=0)

            # Hidden layer gradients
            g_h = g_out @ W2.T                       # (batch, H)
            g_h_pre = g_h * (h_pre > 0)              # ReLU derivative

            # Hidden layer weight gradients
            grad_W1 = flat.T @ g_h_pre + L2 * W1
            grad_b1 = g_h_pre.sum(axis=0)

            # Embedding gradients
            # g_h_pre @ W1.T -> (batch, d*E) -> reshape to (batch, d, E)
            g_flat = g_h_pre @ W1.T                  # (batch, d*E)
            g_emb_x = g_flat.reshape(len(xb), d, E)  # (batch, d, E)

            # Accumulate embedding gradients: for each position and byte value
            grad_emb = np.zeros_like(emb)
            # Use np.add.at for scatter-add
            for pos in range(d):
                bytes_pos = xb[:, pos]               # (batch,)
                np.add.at(grad_emb[pos], bytes_pos, g_emb_x[:, pos, :])
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    # Header: magic, d, E, H, C
    header = struct.pack("<5i", 0x454D4231, d, E, H, C)
    # Embeddings: (d, 256, E) -> flatten in order pos, byte, dim
    emb_flat = emb.reshape(-1).astype("<f4")
    W1_flat = W1.astype("<f4").ravel()
    b1_flat = b1.astype("<f4")
    W2_flat = W2.astype("<f4").ravel()
    b2_flat = b2.astype("<f4")
    out = header + emb_flat.tobytes() + W1_flat.tobytes() + b1_flat.tobytes() + W2_flat.tobytes() + b2_flat.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-emb-mlp inference: ./infer weights.bin in.rec N
 * Each input record: 16 bytes. Output: one byte class index.
 * Weights format (little-endian):
 *   int32 magic=0x454D4231, d, E, H, C
 *   float emb[d][256][E]
 *   float W1[d*E][H], b1[H]
 *   float W2[H][C], b2[C]
 */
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
    if (nw < 20 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C < 1 || C > 256 || E <= 0 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }

    // Expected weight size in floats
    long emb_floats = (long)d * 256 * E;
    long W1_floats = (long)d * E * H;
    long b1_floats = H;
    long W2_floats = (long)H * C;
    long b2_floats = C;
    long total_floats = emb_floats + W1_floats + b1_floats + W2_floats + b2_floats;
    if (nw != 20 + 4 * total_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + emb_floats;
    const float *b1 = W1 + W1_floats;
    const float *W2 = b1 + b1_floats;
    const float *b2 = W2 + W2_floats;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *flat_emb = (float *)malloc(sizeof(float) * d * E);
    float *hidden = (float *)malloc(sizeof(float) * H);
    float *logits = (float *)malloc(sizeof(float) * C);
    if (!flat_emb || !hidden || !logits) { fprintf(stderr, "malloc failed\n"); return 3; }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings
        for (int p = 0; p < d; p++) {
            const float *e = emb + ((long)p * 256 + xi[p]) * E;
            memcpy(flat_emb + p * E, e, E * sizeof(float));
        }

        // Hidden layer: flat_emb (d*E) @ W1 (d*E x H) + b1
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < d * E; j++) sum += flat_emb[j] * W1[(long)j * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f; // ReLU
        }

        // Output layer: hidden (H) @ W2 (H x C) + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(flat_emb); free(hidden); free(logits);
    if (x) free(x);
    return 0;
}
```