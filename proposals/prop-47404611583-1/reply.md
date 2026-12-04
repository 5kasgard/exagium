```hypothesis
Family: label-embedmlp (shared character embeddings + position-specific projection to hidden layer).
Why it should beat Kneser-Ney: learns distributed character representations that generalize across contexts, while position-specific projections capture n-gram statistics up to length 16. The model capacity (embedding 128, hidden 512) exceeds fixed-order smoothing and can model long-range dependencies. Training with Adam on full 24k examples should converge well.
Failure condition: dev accuracy ≤ 0.5157 (Kneser-Ney's score) or inference cost > 2× label-linear.
```

```python
"""label-embedmlp: shared embeddings + position-specific projection to hidden ReLU layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x454D4231, d, E, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
E = 128          # embedding dimension
H = 512          # hidden layer size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 128
EPOCHS = 50
CLIP = 1.0       # gradient clipping

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    """Return gradient of cross-entropy w.r.t. logits, shape (batch, C)."""
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits, dtype=np.float32)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Shared embeddings: (256, E)
    emb = rng.uniform(-1/math.sqrt(E), 1/math.sqrt(E), (256, E)).astype(np.float32)
    # Position-specific projection: (d, E, H)
    W1 = rng.uniform(-math.sqrt(6/(E+H)), math.sqrt(6/(E+H)), (d, E, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # Output layer: (H, C)
    W2 = rng.uniform(-math.sqrt(6/(H+C)), math.sqrt(6/(H+C)), (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state: m, v for each param
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (batch, d)
            yb = y[idx]          # (batch,)

            # Forward
            # Embedding lookup per position: (batch, E) for each position
            # We'll accumulate hidden pre-activation in h_pre (batch, H)
            h_pre = np.zeros((len(idx), H), np.float32)
            for j in range(d):
                # emb[xb[:, j]] -> (batch, E)
                e = emb[xb[:, j]]
                # e @ W1[j] -> (batch, H)
                h_pre += e @ W1[j]
            h_pre += b1
            h = np.maximum(h_pre, 0, dtype=np.float32)  # ReLU
            logits = h @ W2 + b2                         # (batch, C)

            # Loss gradient
            g_logits = softmax_cross_entropy_grad(logits, yb)  # (batch, C)

            # Backward
            # Output layer
            g_W2 = h.T @ g_logits + L2 * W2
            g_b2 = g_logits.sum(axis=0)
            g_h = g_logits @ W2.T
            g_h[h_pre <= 0] = 0.0  # ReLU gradient

            # Position-specific projections and embeddings
            g_W1 = np.zeros_like(W1)
            g_b1 = g_h.sum(axis=0)
            g_emb = np.zeros_like(emb)

            for j in range(d):
                e = emb[xb[:, j]]               # (batch, E)
                g_W1[j] = e.T @ g_h + L2 * W1[j]
                # Gradient w.r.t. embeddings for this position
                g_e = g_h @ W1[j].T             # (batch, E)
                # Accumulate into g_emb using indices xb[:, j]
                np.add.at(g_emb, xb[:, j], g_e)

            grads = [g_emb, g_W1, g_b1, g_W2, g_b2]

            # Gradient clipping (global norm)
            total_norm = math.sqrt(sum((g**2).sum() for g in grads))
            if total_norm > CLIP:
                scale = CLIP / total_norm
                grads = [g * scale for g in grads]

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

    # Precompute T[j][byte] = emb[byte] @ W1[j]  -> shape (d, 256, H)
    T = np.empty((d, 256, H), np.float32)
    for j in range(d):
        T[j] = emb @ W1[j]   # (256, H)

    # Write weights.bin
    magic = 0x454D4231  # 'EMB1'
    header = struct.pack("<5i", magic, d, E, H, C)
    out = header
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embedmlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output: one byte class index.
 * Weights format: magic 0x454D4231, int32 d, E, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 20 + 4L * ((long)d * 256 * H + H + (long)H * C + C);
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
        // Sum T[j][xi[j]]
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += t[h];
        }
        // ReLU
        for (int h = 0; h < H; h++) if (acc[h] < 0.0f) acc[h] = 0.0f;
        // Output layer
        for (int c = 0; c < C; c++) scores[c] = b2[c];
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