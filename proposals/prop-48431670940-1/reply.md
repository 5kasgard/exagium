```hypothesis
Family: label-embed (shared byte embeddings + positional embeddings + one ReLU layer).
Why: Fixed 16-byte context benefits from parameter sharing across positions (unlike per-position one-hot tables) and non-linear composition (unlike n-grams). Embeddings capture byte similarities; positional embeddings retain order. A single hidden layer adds expressive power with modest cost.
Failure: Dev accuracy ≤ 0.5157 (label‑kn) or CPU cost per item ≥ label‑kn.
```

```python
"""label-embed: shared embeddings + positional embeddings + one ReLU layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
E = 32          # embedding size
H = 128         # hidden size
SEED = 1
LR = 0.01
BATCH = 256
EPOCHS = 15
L2 = 1e-5
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
MAGIC = 0x4D4F4431  # "MOD1" little-endian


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

    # Parameters (float32)
    emb = (rng.normal(0, 1, (256, E)) * math.sqrt(1.0 / E)).astype(np.float32)
    pos_emb = (rng.normal(0, 1, (d, E)) * math.sqrt(1.0 / E)).astype(np.float32)
    W1 = (rng.normal(0, 1, (d * E, H)) * math.sqrt(2.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, 1, (H, C)) * math.sqrt(2.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, pos_emb, W1, b1, W2, b2]
    m = [np.zeros_like(p, np.float32) for p in params]
    v = [np.zeros_like(p, np.float32) for p in params]
    t = 0

    # Precompute one-hot indices for embedding lookup
    # We'll do embedding lookup via indexing each batch.
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            # Embedding lookup: (B, d, E)
            x_emb = emb[xb] + pos_emb[None, :, :]   # (B, d, E)
            x_flat = x_emb.reshape(B, d * E)        # (B, d*E)
            h_pre = x_flat @ W1 + b1                # (B, H)
            h = np.maximum(h_pre, 0)                # ReLU
            logits = h @ W2 + b2                    # (B, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B

            # Backward
            grad_W2 = h.T @ probs + L2 * W2
            grad_b2 = probs.sum(axis=0)
            grad_h = probs @ W2.T
            grad_h[h_pre <= 0] = 0.0
            grad_W1 = x_flat.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)
            grad_x_flat = grad_h @ W1.T              # (B, d*E)
            grad_x_emb = grad_x_flat.reshape(B, d, E)  # (B, d, E)

            # Embedding gradients (scatter-add)
            grad_emb = np.zeros_like(emb)
            grad_pos_emb = np.zeros_like(pos_emb)
            # For each position j, accumulate over batch
            for j in range(d):
                bytes_j = xb[:, j]   # (B,)
                np.add.at(grad_emb, bytes_j, grad_x_emb[:, j, :])
                grad_pos_emb[j] += grad_x_emb[:, j, :].sum(axis=0)

            grads = [grad_emb, grad_pos_emb, grad_W1, grad_b1, grad_W2, grad_b2]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * g
                v[i] = BETA2 * v[i] + (1 - BETA2) * (g * g)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Pack weights: magic, d, E, H, C, then arrays in order
    emb, pos_emb, W1, b1, W2, b2 = params
    header = struct.pack("<5i", MAGIC, d, E, H, C)
    body = (emb.astype("<f4").tobytes() +
            pos_emb.astype("<f4").tobytes() +
            W1.astype("<f4").tobytes() +
            b1.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() +
            b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    if (nw < 20 || hd[0] != 0x4D4F4431) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * (256L * E + d * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *pos_emb = emb + 256L * E;
    const float *W1 = pos_emb + (long)d * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_flat = malloc(sizeof(float) * d * E);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding + positional
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * E;
            const float *p = pos_emb + (long)j * E;
            float *dst = x_flat + (long)j * E;
            for (int k = 0; k < E; k++) dst[k] = e[k] + p[k];
        }

        // Hidden layer: h = ReLU(x_flat @ W1 + b1)
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += x_flat[v] * W1[(long)v * H + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(long)u * C + c];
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