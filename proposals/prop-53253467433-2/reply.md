```hypothesis
Family: label-embmlp — a tiny MLP with per-feature embeddings (E=4, H=32) instead of one-hot.
Why: The current linear/MLP families one-hot encode categorical features, creating a sparse 2.5k-dim vector; embeddings densify this to 56 dims, capture category similarity, and reduce parameters (~16k vs 100k+). This should match or beat GBDT accuracy (0.8664) at lower latency (<2000 Ir/item).
Failure signal: If dev accuracy ≤ 0.860 or Ir/item > 3000, the embedding capacity or training regimen is insufficient.
```

```python
"""label-embmlp: per-feature embeddings + 1 ReLU hidden layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on tuning split (last 20% of train.in)
E = 4          # embedding dimension per feature
H = 32         # hidden layer size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Embeddings: [d, 256, E]
    emb = rng.normal(0, 0.01, size=(d, 256, E)).astype(np.float32)
    # Hidden layer: [d*E, H]
    fan_in = d * E
    W1 = rng.uniform(-1, 1, (fan_in, H)).astype(np.float32) * math.sqrt(6.0 / (fan_in + H))
    b1 = np.zeros(H, np.float32)
    # Output layer: [H, C]
    W2 = rng.uniform(-1, 1, (H, C)).astype(np.float32) * math.sqrt(6.0 / (H + C))
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(Xb):
        # Xb: [B, d] uint8
        B = Xb.shape[0]
        # Gather embeddings: [B, d, E]
        embs = emb[Xb]  # advanced indexing
        x = embs.reshape(B, -1)  # [B, d*E]
        h = x @ W1 + b1
        h = np.maximum(h, 0)
        logits = h @ W2 + b2
        return x, h, logits

    def loss_grad(logits, yb):
        B = logits.shape[0]
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        grad_logits = probs / B
        loss = -np.log(probs[np.arange(B), yb] + 1).mean()  # not used, but ok
        return grad_logits.astype(np.float32)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            x, h, logits = forward(Xb)
            g_logits = loss_grad(logits, yb)

            # Backprop
            g_W2 = h.T @ g_logits + L2 * W2
            g_b2 = g_logits.sum(axis=0)
            g_h = g_logits @ W2.T
            g_h[h <= 0] = 0
            g_W1 = x.T @ g_h + L2 * W1
            g_b1 = g_h.sum(axis=0)
            # Embedding gradients: scatter-add
            g_emb = np.zeros_like(emb)
            g_x = g_h @ W1.T  # [B, d*E]
            g_x = g_x.reshape(len(idx), d, E)
            # For each feature, accumulate gradients
            for j in range(d):
                np.add.at(g_emb[j], Xb[:, j], g_x[:, j])

            grads = [g_emb, g_W1, g_b1, g_W2, g_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * gr * gr
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights: magic, d, E, H, C; then emb[d][256][E], W1, b1, W2, b2 (all float32 little-endian)
    out = struct.pack("<5i", 0x454D424C, d, E, H, C)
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
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index. */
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
    if (C != 2 || d <= 0 || E <= 0 || H <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }

    size_t emb_sz = (size_t)d * 256 * E;
    size_t w1_sz  = (size_t)d * E * H;
    size_t w2_sz  = (size_t)H * C;
    long expected = 20 + 4L * (emb_sz + w1_sz + H + w2_sz + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1  = emb + emb_sz;
    const float *b1  = W1 + w1_sz;
    const float *W2  = b1 + H;
    const float *b2  = W2 + w2_sz;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings into x_vec [d*E]
        float *x_vec = hidden; // reuse hidden buffer for input (size H >= d*E? not guaranteed)
        // We'll allocate a separate buffer for input
        static float x_buf[14 * 4]; // max d=14, E=4 -> 56
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((size_t)j * 256 + xi[j]) * E;
            memcpy(x_buf + j * E, e, E * sizeof(float));
        }

        // Hidden layer: ReLU(x_vec @ W1 + b1)
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += x_buf[v] * W1[(size_t)v * H + u];
            hidden[u] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += hidden[u] * W2[(size_t)u * C + c];
            logits[c] = sum;
        }

        unsigned char best = logits[0] >= logits[1] ? 0 : 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```