```hypothesis
Family: embed-mlp (character embedding + 2-hidden-layer MLP). Why: fixed 16-byte context benefits from learned embeddings and nonlinear interactions; n-grams (label-kn) lack representation sharing. Failure: dev accuracy ≤ 0.5157 (label-kn) or inference > 2× label-linear ns/item.
```

```python
"""Embed-MLP: character embeddings + two ReLU layers for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
E = 32          # embedding dimension
H1 = 256        # first hidden layer
H2 = 256        # second hidden layer
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 50
MAGIC = 0x4E4E4D4C  # "NMDL" little-endian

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
    class_chars = card["class_chars"]   # list of 65 single-character strings
    # Build byte->index mapping (0..64)
    byte_to_idx = np.full(256, -1, dtype=np.int32)
    for idx, ch in enumerate(class_chars):
        byte_to_idx[ord(ch)] = idx

    # Load training data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]
    # Map input bytes to indices (assume all bytes are in vocabulary)
    X = byte_to_idx[X_bytes]            # (N, d) int32
    assert np.all(X >= 0), "Unknown byte in training input"

    rng = np.random.default_rng(SEED)
    V = C  # vocabulary size equals number of classes

    # Initialize parameters
    emb = (rng.uniform(-1, 1, (V, E)) * math.sqrt(6.0 / V)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d * E, H1)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2, W3, b3]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x_idx = X[idx]          # (B, d)
            yy = y[idx]             # (B,)
            B = x_idx.shape[0]

            # Forward
            # Embedding lookup: (B, d, E)
            x_emb = emb[x_idx]      # (B, d, E)
            x_flat = x_emb.reshape(B, d * E)   # (B, d*E)

            h1_pre = x_flat @ W1 + b1           # (B, H1)
            h1 = np.maximum(h1_pre, 0)          # ReLU
            h2_pre = h1 @ W2 + b2               # (B, H2)
            h2 = np.maximum(h2_pre, 0)          # ReLU
            logits = h2 @ W3 + b3               # (B, C)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B             # (B, C)

            # Backprop
            grad_W3 = h2.T @ grad_logits + L2 * W3
            grad_b3 = grad_logits.sum(axis=0)
            grad_h2 = grad_logits @ W3.T
            grad_h2[h2_pre <= 0] = 0.0          # ReLU derivative

            grad_W2 = h1.T @ grad_h2 + L2 * W2
            grad_b2 = grad_h2.sum(axis=0)
            grad_h1 = grad_h2 @ W2.T
            grad_h1[h1_pre <= 0] = 0.0

            grad_W1 = x_flat.T @ grad_h1 + L2 * W1
            grad_b1 = grad_h1.sum(axis=0)

            # Embedding gradients: scatter-add
            grad_emb = np.zeros_like(emb)
            # grad_x_flat = grad_h1 @ W1.T  # (B, d*E)
            # Reshape to (B, d, E) and scatter
            grad_x_flat = grad_h1 @ W1.T
            grad_x_emb = grad_x_flat.reshape(B, d, E)
            # Efficient scatter-add using np.add.at
            np.add.at(grad_emb, x_idx.reshape(-1), grad_x_emb.reshape(-1, E))

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights.bin
    # Layout: magic, d, V, E, H1, H2, C (all int32)
    # Then float32 arrays in order: emb, W1, b1, W2, b2, W3, b3
    header = struct.pack("<7i", MAGIC, d, V, E, H1, H2, C)
    body = (
        emb.astype("<f4").tobytes() +
        W1.astype("<f4").tobytes() +
        b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes() +
        W3.astype("<f4").tobytes() +
        b3.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* Embed-MLP inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (context). Output record: 1 byte (class index 0..64). */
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
    if (nw < 28 || hd[0] != 0x4E4E4D4C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], V = hd[2], E = hd[3], H1 = hd[4], H2 = hd[5], C = hd[6];
    if (d != 16 || V != 65 || C != 65 || E != 32 || H1 != 256 || H2 != 256) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    long expected = 28 + 4L * ((long)V * E + (long)d * E * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 7);
    const float *W1 = emb + (long)V * E;
    const float *b1 = W1 + (long)d * E * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_flat = malloc(sizeof(float) * d * E);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);
    if (!x_flat || !h1 || !h2 || !logits) { fprintf(stderr, "malloc failed\n"); return 3; }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup: concatenate embeddings for each of the 16 bytes
        for (int j = 0; j < d; j++) {
            unsigned char byte = xi[j];
            if (byte >= V) byte = 0; // fallback, should not happen
            const float *e = emb + (long)byte * E;
            memcpy(x_flat + j * E, e, E * sizeof(float));
        }

        // h1 = ReLU(x_flat @ W1 + b1)
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += x_flat[v] * W1[(long)v * H1 + u];
            h1[u] = sum > 0.0f ? sum : 0.0f;
        }

        // h2 = ReLU(h1 @ W2 + b2)
        for (int u = 0; u < H2; u++) {
            float sum = b2[u];
            for (int v = 0; v < H1; v++) sum += h1[v] * W2[(long)v * H2 + u];
            h2[u] = sum > 0.0f ? sum : 0.0f;
        }

        // logits = h2 @ W3 + b3
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int u = 0; u < H2; u++) sum += h2[u] * W3[(long)u * C + c];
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