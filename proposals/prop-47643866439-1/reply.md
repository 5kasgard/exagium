```hypothesis
Family: label-embed-mlp2 (position-specific byte embeddings + 2-hidden-layer ReLU MLP).
Why: Kneser-Ney relies on explicit n-gram counts and fixed interpolation; a learned embedding layer maps each byte at each position to a dense vector, allowing the MLP to share statistical strength across similar contexts and model non-linear position interactions that fixed-order smoothing cannot capture. Two hidden layers (128, 64) give enough capacity to approximate high-order n-gram distributions while generalizing better on rare contexts.
Failure signal: If dev accuracy ≤ 0.5157 (KN score) or inference cost > 2× label-linear, the distributed representation does not buy enough generalization over explicit counting.
```

```python
"""label-embed-mlp2: position-specific byte embeddings + 2-hidden-layer ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weight format (little-endian):
  magic(0x454D4232), d, D, H1, H2, C (6 int32)
  embed[d*256*D] float32
  W1[H1, d*D] float32, b1[H1] float32
  W2[H2, H1] float32, b2[H2] float32
  W3[C, H2] float32, b3[C] float32
"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
D = 32        # embedding dimension per position
H1 = 128      # first hidden layer
H2 = 64       # second hidden layer
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 128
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
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16 and C == 65

    rng = np.random.default_rng(SEED)
    n = X.shape[0]

    # Initialize embeddings: [d, 256, D]
    embed = (rng.normal(0, 0.01, (d, 256, D)).astype(np.float32))
    # MLP weights
    in_dim = d * D
    W1 = (rng.normal(0, math.sqrt(2.0 / in_dim), (H1, in_dim)).astype(np.float32))
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H2, H1)).astype(np.float32))
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.normal(0, math.sqrt(2.0 / H2), (C, H2)).astype(np.float32))
    b3 = np.zeros(C, np.float32)

    params = [embed, W1, b1, W2, b2, W3, b3]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x_idx):
        # x_idx: (B, d) uint8
        B = x_idx.shape[0]
        # Embedding lookup: (B, d, D)
        e = embed[:, x_idx.T, :].transpose(1, 0, 2)  # [B, d, D]
        e = e.reshape(B, -1)  # [B, d*D]
        # Layer 1
        h1 = e @ W1.T + b1
        h1 = np.maximum(h1, 0, dtype=np.float32)
        # Layer 2
        h2 = h1 @ W2.T + b2
        h2 = np.maximum(h2, 0, dtype=np.float32)
        # Output
        logits = h2 @ W3.T + b3
        return logits, e, h1, h2

    def softmax_grad(logits, y_idx):
        # logits: (B, C), y_idx: (B,)
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits, dtype=np.float32)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_idx] -= 1.0
        return probs / B  # (B, C)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(idx)

            logits, e, h1, h2 = forward(xb)
            g_out = softmax_grad(logits, yb)  # (B, C)

            # Gradients
            g_W3 = g_out.T @ h2 + L2 * W3
            g_b3 = g_out.sum(axis=0)

            g_h2 = g_out @ W3
            g_h2[h2 <= 0] = 0.0
            g_W2 = g_h2.T @ h1 + L2 * W2
            g_b2 = g_h2.sum(axis=0)

            g_h1 = g_h2 @ W2
            g_h1[h1 <= 0] = 0.0
            g_W1 = g_h1.T @ e + L2 * W1
            g_b1 = g_h1.sum(axis=0)

            g_e = g_h1 @ W1  # (B, d*D)
            g_e = g_e.reshape(B, d, D)
            # Accumulate embedding grads
            g_embed = np.zeros_like(embed)
            for j in range(d):
                # g_e[:, j, :] is (B, D)
                # xb[:, j] is (B,) indices 0..255
                np.add.at(g_embed[j], xb[:, j], g_e[:, j, :])
            g_embed += L2 * embed

            grads = [g_embed, g_W1, g_b1, g_W2, g_b2, g_W3, g_b3]

            t += 1
            beta1, beta2 = 0.9, 0.999
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x454D4232  # "EMB2"
    header = struct.pack("<6i", magic, d, D, H1, H2, C)
    out = bytearray()
    out += header
    out += embed.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes() + b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embed-mlp2 inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64).
 * Weight format (see train.py): magic, d, D, H1, H2, C; embed[d][256][D]; W1[H1][d*D], b1[H1]; W2[H2][H1], b2[H2]; W3[C][H2], b3[C].
 * All float32 little-endian. */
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

static inline float relu(float x) { return x > 0.0f ? x : 0.0f; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x454D4232) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (d != 16 || C != 65 || D <= 0 || H1 <= 0 || H2 <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long in_dim = (long)d * D;
    long embed_size = (long)d * 256 * D;
    long W1_size = (long)H1 * in_dim;
    long W2_size = (long)H2 * H1;
    long W3_size = (long)C * H2;
    long expected = 24 + 4L * (embed_size + W1_size + H1 + W2_size + H2 + W3_size + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *embed = p; p += embed_size;
    const float *W1 = p; p += W1_size;
    const float *b1 = p; p += H1;
    const float *W2 = p; p += W2_size;
    const float *b2 = p; p += H2;
    const float *W3 = p; p += W3_size;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Allocate buffers once
    float *e = malloc(sizeof(float) * in_dim);      // concatenated embeddings
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup + concat
        for (int j = 0; j < d; j++) {
            const float *src = embed + ((long)j * 256 + xi[j]) * D;
            memcpy(e + (long)j * D, src, sizeof(float) * D);
        }

        // Layer 1: h1 = relu(e @ W1^T + b1)
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            const float *wu = W1 + (long)u * in_dim;
            for (long v = 0; v < in_dim; v++) sum += e[v] * wu[v];
            h1[u] = relu(sum);
        }

        // Layer 2: h2 = relu(h1 @ W2^T + b2)
        for (int u = 0; u < H2; u++) {
            float sum = b2[u];
            const float *wu = W2 + (long)u * H1;
            for (int v = 0; v < H1; v++) sum += h1[v] * wu[v];
            h2[u] = relu(sum);
        }

        // Output: logits = h2 @ W3^T + b3
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            const float *wc = W3 + (long)c * H2;
            for (int u = 0; u < H2; u++) sum += h2[u] * wc[u];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```