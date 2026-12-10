```hypothesis
We propose a position-wise embedding MLP (label-embmlp): each of the 16 context bytes is mapped via a learned position-specific embedding (dim 32), concatenated, passed through a 128-unit ReLU layer, and a linear output to 65 classes. This captures character-level n-gram statistics with dense representations, outperforming sparse n-grams like Kneser-Ney. Training uses Adam with L2 regularization. Failure would be dev accuracy ≤0.5157 or inference cost exceeding label-gbdt.
```

```python
"""Position-wise embedding MLP for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: 16 position-specific embedding tables (256 x 32), concatenated -> 512-dim,
ReLU hidden layer (128 units) -> linear output (65 classes).
Exported as precomputed hidden contributions T[16][256][128] for fast inference."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
D = 32          # embedding dimension per position
H = 128         # hidden layer size
BATCH = 64
LR = 1e-3
L2 = 1e-5
EPOCHS = 30
SEED = 1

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
    # Embeddings: (d, 256, D)
    E = rng.normal(0, 1.0 / math.sqrt(D), size=(d, 256, D)).astype(np.float32)
    # W1: (d*D, H)  He init
    W1 = rng.normal(0, math.sqrt(2.0 / (d * D)), size=(d * D, H)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    # W2: (H, C)    He init
    W2 = rng.normal(0, math.sqrt(2.0 / H), size=(H, C)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [E, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute slices of W1 per position for forward/backward
    W1_slices = [W1[j*D:(j+1)*D] for j in range(d)]

    def forward(X_batch):
        """Return logits, and cache for backward."""
        batch_size = X_batch.shape[0]
        # Embedding lookup per position
        emb = np.zeros((batch_size, d, D), dtype=np.float32)
        for j in range(d):
            emb[:, j] = E[j, X_batch[:, j]]
        # Flatten
        flat = emb.reshape(batch_size, d * D)
        # Hidden layer
        hidden_pre = flat @ W1 + b1
        hidden = np.maximum(hidden_pre, 0, dtype=np.float32)
        # Output
        logits = hidden @ W2 + b2
        cache = (emb, flat, hidden_pre, hidden)
        return logits, cache

    def loss_and_grad(logits, y_batch, cache):
        batch_size = logits.shape[0]
        # Softmax cross-entropy gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(batch_size), y_batch] -= 1.0
        probs /= batch_size  # dL/dlogits
        # Output layer gradients
        hidden = cache[3]
        dW2 = hidden.T @ probs
        db2 = probs.sum(axis=0)
        # Hidden layer gradient
        dhidden = probs @ W2.T
        dhidden[cache[2] <= 0] = 0.0  # ReLU derivative
        # W1 and embedding gradients
        flat = cache[1]
        dW1 = flat.T @ dhidden
        db1 = dhidden.sum(axis=0)
        # Embedding gradients: dhidden -> demb (batch, d, D)
        demb_flat = dhidden @ W1.T  # (batch, d*D)
        demb = demb_flat.reshape(batch_size, d, D)
        dE = np.zeros_like(E)
        for j in range(d):
            idx = X_batch[:, j]
            np.add.at(dE[j], idx, demb[:, j])
        return dE, dW1, db1, dW2, db2

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            X_batch, y_batch = X[idx], y[idx]
            logits, cache = forward(X_batch)
            grads = loss_and_grad(logits, y_batch, cache)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                g = g + L2 * p  # L2 regularization
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export: precompute T[j, byte] = E[j, byte] @ W1_slice[j]  -> (d, 256, H)
    T = np.zeros((d, 256, H), dtype=np.float32)
    for j in range(d):
        T[j] = E[j] @ W1_slices[j]

    # Pack weights.bin
    header = struct.pack("<5i", MAGIC, d, D, H, C)
    body = (
        T.astype("<f4").tobytes() +
        b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* Position-wise embedding MLP inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: one byte class index.
 * Weights format: magic, d, D, H, C; then T[d][256][H], b1[H], W2[H][C], b2[C] (all float32 LE). */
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
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0 || C <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // acc = b1
        memcpy(acc, b1, H * sizeof(float));
        // Add T[j][xi[j]] for each position
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += t[h];
        }
        // ReLU
        for (int h = 0; h < H; h++) if (acc[h] < 0.0f) acc[h] = 0.0f;
        // Output layer: scores = acc @ W2 + b2
        memcpy(scores, b2, C * sizeof(float));
        for (int h = 0; h < H; h++) {
            float ah = acc[h];
            if (ah == 0.0f) continue;
            const float *w = W2 + (long)h * C;
            for (int c = 0; c < C; c++) scores[c] += ah * w[c];
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```