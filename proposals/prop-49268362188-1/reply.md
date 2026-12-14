```hypothesis
A deeper MLP with three hidden layers (256, 128, 64) and ReLU activations can model high-order character interactions better than shallow tables or n-grams. The per-position one-hot encoding preserves positional information critical for short-context language modeling. If dev accuracy stays below 0.5157, the model lacks capacity or the optimization gets stuck in poor minima despite Adam and L2.
```

```python
"""Deep MLP family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position one-hot (16*256) -> Linear(256) -> ReLU -> Linear(128) -> ReLU -> Linear(64) -> ReLU -> Linear(65).
Adam lr=1e-3, L2=1e-4, batch=128, epochs=50, seed=1. Deterministic single-threaded numpy.
Weights format (little-endian):
  int32 magic=0x4D4C5044, d=16, H1=256, H2=128, H3=64, C=65
  float32 T[d][256][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][H3], b3[H3], W4[H3][C], b4[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 128
EPOCHS = 50
H1, H2, H3 = 256, 128, 64
MAGIC = 0x4D4C5044  # 'MLPD'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def relu(x):
    return np.maximum(x, 0, dtype=np.float32)

def relu_grad(x):
    return (x > 0).astype(np.float32)

def softmax_cross_entropy_grad(logits, y):
    """logits: (B, C), y: (B,) -> gradient dL/dlogits (B, C)"""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    assert d == 16 and C == 65

    # One-hot encoding per position: we will use the table trick at export time.
    # For training we build a design matrix of shape (n, d*256) but that's 4096 cols.
    # Instead we keep X as indices and use embedding lookup via T tables during forward.
    # However for simplicity in training we can expand to one-hot (n, d*256) since n=24000 is small.
    n = X.shape[0]
    # Build one-hot matrix: each position 0..15 has 256 dims.
    X_oh = np.zeros((n, d * 256), dtype=np.float32)
    for j in range(d):
        X_oh[np.arange(n), j * 256 + X[:, j]] = 1.0

    rng = np.random.default_rng(SEED)
    # He initialization for ReLU
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * 256)), (d * 256, H1))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H1, H2))).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.normal(0, math.sqrt(2.0 / H2), (H2, H3))).astype(np.float32)
    b3 = np.zeros(H3, np.float32)
    W4 = (rng.normal(0, math.sqrt(2.0 / H3), (H3, C))).astype(np.float32)
    b4 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2, W3, b3, W4, b4]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_oh[idx]
            yy = y[idx]
            # Forward
            h1 = relu(x @ W1 + b1)
            h2 = relu(h1 @ W2 + b2)
            h3 = relu(h2 @ W3 + b3)
            logits = h3 @ W4 + b4
            # Loss gradient
            g_logits = softmax_cross_entropy_grad(logits, yy)
            # Backward
            g_W4 = h3.T @ g_logits + L2 * W4
            g_b4 = g_logits.sum(axis=0)
            g_h3 = g_logits @ W4.T * relu_grad(h3)
            g_W3 = h2.T @ g_h3 + L2 * W3
            g_b3 = g_h3.sum(axis=0)
            g_h2 = g_h3 @ W3.T * relu_grad(h2)
            g_W2 = h1.T @ g_h2 + L2 * W2
            g_b2 = g_h2.sum(axis=0)
            g_h1 = g_h2 @ W2.T * relu_grad(h1)
            g_W1 = x.T @ g_h1 + L2 * W1
            g_b1 = g_h1.sum(axis=0)

            grads = [g_W1, g_b1, g_W2, g_b2, g_W3, g_b3, g_W4, g_b4]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * gr * gr
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export as per-position tables T[j][byte][H1] to match infer.c expectations
    # We have W1 of shape (d*256, H1). Reshape to (d, 256, H1)
    T = W1.reshape(d, 256, H1)
    # Write weights.bin
    header = struct.pack("<6i", MAGIC, d, H1, H2, H3, C)
    body = (
        T.astype("<f4").tobytes() +
        b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes() +
        W3.astype("<f4").tobytes() +
        b3.astype("<f4").tobytes() +
        W4.astype("<f4").tobytes() +
        b4.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* Deep MLP (3 hidden layers) for label tasks: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte class index.
 * Weights format (little-endian):
 *   int32 magic=0x4D4C5044, d=16, H1=256, H2=128, H3=64, C=65
 *   float32 T[d][256][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][H3], b3[H3], W4[H3][C], b4[C] */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static inline float relu(float x) { return x > 0.0f ? x : 0.0f; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x4D4C5044) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], H3 = hd[4], C = hd[5];
    if (d != 16 || C < 1 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }

    long expected = 24
        + 4L * ((long)d * 256 * H1 + H1)
        + 4L * ((long)H1 * H2 + H2)
        + 4L * ((long)H2 * H3 + H3)
        + 4L * ((long)H3 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *T = p; p += (long)d * 256 * H1;
    const float *b1 = p; p += H1;
    const float *W2 = p; p += (long)H1 * H2;
    const float *b2 = p; p += H2;
    const float *W3 = p; p += (long)H2 * H3;
    const float *b3 = p; p += H3;
    const float *W4 = p; p += (long)H3 * C;
    const float *b4 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *h3 = malloc(sizeof(float) * H3);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Layer 1: h1 = relu( sum_j T[j][xi[j]] + b1 )
        for (int u = 0; u < H1; u++) h1[u] = b1[u];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) h1[u] += t[u];
        }
        for (int u = 0; u < H1; u++) h1[u] = relu(h1[u]);

        // Layer 2: h2 = relu( h1 @ W2 + b2 )
        for (int v = 0; v < H2; v++) {
            float sum = b2[v];
            for (int u = 0; u < H1; u++) sum += h1[u] * W2[(long)u * H2 + v];
            h2[v] = relu(sum);
        }

        // Layer 3: h3 = relu( h2 @ W3 + b3 )
        for (int w = 0; w < H3; w++) {
            float sum = b3[w];
            for (int v = 0; v < H2; v++) sum += h2[v] * W3[(long)v * H3 + w];
            h3[w] = relu(sum);
        }

        // Output: logits = h3 @ W4 + b4
        for (int c = 0; c < C; c++) {
            float sum = b4[c];
            for (int w = 0; w < H3; w++) sum += h3[w] * W4[(long)w * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h1); free(h2); free(h3); free(logits);
    return 0;
}
```