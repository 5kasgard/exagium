```hypothesis
Family: label-embedmlp (position-specific embeddings + one ReLU hidden layer).
Why: Character-level prediction benefits from distributed representations that capture similarities between characters and positional context. Embeddings reduce the high-dimensional one-hot input (16×256) to a dense space, allowing the hidden layer to model interactions more efficiently than linear or n-gram models. Position-specific embeddings preserve positional information without requiring a separate positional encoding.
Failure: If dev accuracy ≤ 0.5157 (label-kn) or inference cost exceeds label-gbdt significantly.
```

```python
"""label-embedmlp: position-specific embeddings + one ReLU hidden layer for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
E = 64          # embedding dimension per position
H = 256         # hidden layer size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 128
MAX_EPOCHS = 50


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
    d = card["input"]["bytes"]   # 16
    C = card["classes"]          # 65
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Position-specific embeddings: (d, 256, E)
    emb = rng.normal(0, 0.01, size=(d, 256, E)).astype(np.float32)
    # Hidden layer: (d*E, H)
    W1 = rng.normal(0, math.sqrt(2.0 / (d * E)), size=(d * E, H)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    # Output layer: (H, C)
    W2 = rng.normal(0, math.sqrt(2.0 / H), size=(H, C)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [emb, W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Embedding lookup: concatenate position-specific embeddings
            h = np.zeros((B, d * E), dtype=np.float32)
            for p in range(d):
                h[:, p * E:(p + 1) * E] = emb[p, xb[:, p], :]

            # Hidden layer with ReLU
            a1 = h @ W1 + b1
            h1 = np.maximum(a1, 0)

            # Output layer
            logits = h1 @ W2 + b2

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B

            # Backprop
            grad_W2 = h1.T @ probs
            grad_b2 = probs.sum(axis=0)
            grad_h1 = probs @ W2.T
            grad_a1 = grad_h1 * (a1 > 0)
            grad_W1 = h.T @ grad_a1
            grad_b1 = grad_a1.sum(axis=0)
            grad_h = grad_a1 @ W1.T

            grad_emb = np.zeros_like(emb)
            for p in range(d):
                np.add.at(grad_emb[p], xb[:, p], grad_h[:, p * E:(p + 1) * E])

            # L2 regularization
            grad_W1 += L2 * W1
            grad_W2 += L2 * W2
            grad_emb += L2 * emb

            # Adam update
            t += 1
            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights: magic, d, E, H, C; then emb, W1, b1, W2, b2 (all float32 little-endian)
    magic = 0x4C424D45  # "LBME"
    out = struct.pack("<5i", magic, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embedmlp inference: ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte (class index 0..64). */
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
    if (nw < 20 || hd[0] != 0x4C424D45) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad header\n"); return 3; }

    // Expected weight size: emb(d*256*E) + W1(d*E*H) + b1(H) + W2(H*C) + b2(C) floats, plus 20-byte header
    long expected = 20 + 4L * ((long)d * 256 * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * (d * E));
    float *h1 = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup and concatenation
        for (int p = 0; p < d; p++) {
            const float *e = emb + ((long)p * 256 + xi[p]) * E;
            memcpy(hidden + p * E, e, E * sizeof(float));
        }

        // Hidden layer: h1 = ReLU(hidden * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < d * E; j++) sum += hidden[j] * W1[(long)j * H + h];
            h1[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer: logits = h1 * W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += h1[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(hidden); free(h1); free(logits);
    return 0;
}
```