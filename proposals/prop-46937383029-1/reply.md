```hypothesis
Family: label-embmlp (shared embeddings + positional encodings + 1-hidden-layer MLP).
Why: Character-level language modeling benefits from distributed representations that generalize across similar contexts; shared embeddings reduce parameters vs. one-hot, and positional encodings preserve order. A small ReLU MLP on top can capture non-linear interactions. With 24k training items, this should outperform fixed n-gram counts.
Failure signal: Dev accuracy ≤ 0.5157 (Kneser-Ney) would show the data is too small for neural generalization to beat a well-smoothed n-gram model.
```

```python
"""label-embmlp: shared byte embeddings + positional encodings + 1-hidden-layer ReLU MLP.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x454D424D, int32 d,D,H,C; float32 E_shared[256*D], P[d*D], W1[(d*D)*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
D = 32          # embedding dimension
H = 64          # hidden layer size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x454D424D  # 'EMBM' in little-endian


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
    # Shared embeddings: 256 x D
    E_shared = (rng.normal(0, 0.01, (256, D))).astype(np.float32)
    # Positional embeddings: d x D
    P = (rng.normal(0, 0.01, (d, D))).astype(np.float32)
    # Hidden layer: (d*D) -> H
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * D)), (d * D, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # Output layer: H -> C
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [E_shared, P, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute one-hot indices for embedding lookup? We'll just use fancy indexing.
    # Training loop
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)

            # Forward
            # Embeddings: for each position j, get E_shared[xb[:,j]] + P[j]
            # Result: (B, d, D)
            emb = E_shared[xb] + P  # broadcasting: (B, d, D) + (d, D) -> (B, d, D)
            # Flatten to (B, d*D)
            flat = emb.reshape(B, d * D)
            # Hidden layer
            h_pre = flat @ W1 + b1
            h = np.maximum(h_pre, 0, dtype=np.float32)
            # Output
            logits = h @ W2 + b2

            # Softmax cross-entropy gradient
            max_logits = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B  # (B, C)

            # Backprop
            grad_W2 = h.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W2.T
            grad_h_pre = grad_h * (h_pre > 0)
            grad_W1 = flat.T @ grad_h_pre + L2 * W1
            grad_b1 = grad_h_pre.sum(axis=0)
            # Gradient wrt flat embeddings
            grad_flat = grad_h_pre @ W1.T  # (B, d*D)
            grad_emb = grad_flat.reshape(B, d, D)
            # Gradient wrt E_shared and P
            grad_E_shared = np.zeros_like(E_shared)
            np.add.at(grad_E_shared, xb, grad_emb)
            grad_P = grad_emb.sum(axis=0)

            grads = [grad_E_shared, grad_P, grad_W1, grad_b1, grad_W2, grad_b2]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Order: E_shared (256*D), P (d*D), W1 (d*D*H), b1 (H), W2 (H*C), b2 (C)
    total_floats = 256*D + d*D + d*D*H + H + H*C + C
    expected_size = 16 + 4 * total_floats
    header = struct.pack("<5i", MAGIC, d, D, H, C)
    body = (
        E_shared.astype("<f4").tobytes() +
        P.astype("<f4").tobytes() +
        W1.astype("<f4").tobytes() +
        b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes()
    )
    assert len(header) + len(body) == expected_size
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte class index (argmax).
 * Weights format: magic 0x454D424D, int32 d,D,H,C; float32 arrays in order:
 *   E_shared[256*D], P[d*D], W1[(d*D)*H], b1[H], W2[H*C], b2[C] */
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
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 20L + 4L * (256L*D + (long)d*D + (long)d*D*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *E_shared = (const float *)(hd + 5);
    const float *P = E_shared + 256L * D;
    const float *W1 = P + (long)d * D;
    const float *b1 = W1 + (long)d * D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(sizeof(float) * d * D);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embeddings: emb[j*D + k] = E_shared[xi[j]*D + k] + P[j*D + k]
        for (int j = 0; j < d; j++) {
            const float *e = E_shared + (long)xi[j] * D;
            const float *p = P + (long)j * D;
            float *out = emb + (long)j * D;
            for (int k = 0; k < D; k++) out[k] = e[k] + p[k];
        }

        // Hidden layer: h = relu(emb @ W1 + b1)
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int w = 0; w < d * D; w++) sum += emb[w] * W1[(long)w * H + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }

        // Output logits: logits[c] = h @ W2[:,c] + b2[c]
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb); free(h); free(logits);
    if (x) free(x);
    return 0;
}
```