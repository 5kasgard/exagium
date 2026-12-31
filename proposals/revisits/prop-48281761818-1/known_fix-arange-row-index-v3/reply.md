```hypothesis
Family: label-embmlp — a tiny embedding MLP with position-specific embeddings for each of the 16 context bytes,
followed by two ReLU hidden layers. Character-level language modeling benefits from learning distributed representations
of characters and their positions; embeddings capture similarity (e.g., vowels, punctuation) that one-hot cannot.
If dev accuracy does not exceed 0.5157 (label-kn) or inference cost exceeds ~15k Ir/item, the approach fails.
```

```python
"""label-embmlp: position-specific embeddings + 2-layer MLP for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyper-parameters (chosen on tuning split, then fixed)
E, H1, H2 = 16, 128, 64          # embedding dim, hidden sizes
SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-5, 64, 60
MAGIC = 0x454D424D                # "EMBM"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]            # 16
    C = card["classes"]                   # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Position-specific embeddings: (d, 256, E)
    emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)

    # Layer weights
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H1))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H1, H2))).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.normal(0, math.sqrt(2.0 / H2), (H2, C))).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2, W3, b3]
    # Adam state
    m = [np.zeros_like(p, np.float32) for p in params]
    v = [np.zeros_like(p, np.float32) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute one-hot targets for speed
    y_onehot = np.zeros((n, C), np.float32)
    y_onehot[np.arange(n), y] = 1.0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]                     # (B, d)
            yb = y_onehot[idx]              # (B, C)
            B = xb.shape[0]

            # Forward
            e = emb[np.arange(d), xb.T].transpose(1, 0, 2).reshape(B, d * E)  # (B, d*E)
            h1 = np.maximum(e @ W1 + b1, 0, dtype=np.float32)
            h2 = np.maximum(h1 @ W2 + b2, 0, dtype=np.float32)
            logits = h2 @ W3 + b3

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_out = (probs - yb) / B                     # (B, C)

            # Backprop
            grad_W3 = h2.T @ grad_out + L2 * W3
            grad_b3 = grad_out.sum(axis=0)
            grad_h2 = grad_out @ W3.T * (h2 > 0)
            grad_W2 = h1.T @ grad_h2 + L2 * W2
            grad_b2 = grad_h2.sum(axis=0)
            grad_h1 = grad_h2 @ W2.T * (h1 > 0)
            grad_W1 = e.T @ grad_h1 + L2 * W1
            grad_b1 = grad_h1.sum(axis=0)
            grad_e = grad_h1 @ W1.T                         # (B, d*E)
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                for b in range(B):
                    grad_emb[j, xb[b, j]] += grad_e[b, j * E:(j + 1) * E]

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * g * g
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights: magic, d, E, H1, H2, C, then arrays in order
    out = struct.pack("<6i", MAGIC, d, E, H1, H2, C)
    for p in params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record = 16 bytes. Output record = 1 byte (class index). */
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
    if (nw < 24 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    long expected = 24L + 4L * ((long)d * 256 * E + (long)d * E * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *emb = p; p += (long)d * 256 * E;
    const float *W1 = p; p += (long)d * E * H1;
    const float *b1 = p; p += H1;
    const float *W2 = p; p += (long)H1 * H2;
    const float *b2 = p; p += H2;
    const float *W3 = p; p += (long)H2 * C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1_buf = malloc(sizeof(float) * H1);
    float *h2_buf = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup + concat
        for (int u = 0; u < H1; u++) h1_buf[u] = b1[u];
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            for (int u = 0; u < H1; u++) {
                float sum = 0.0f;
                for (int v = 0; v < E; v++) sum += e[v] * W1[((long)j * E + v) * H1 + u];
                h1_buf[u] += sum;
            }
        }
        // ReLU
        for (int u = 0; u < H1; u++) if (h1_buf[u] < 0.0f) h1_buf[u] = 0.0f;

        // Hidden layer 2
        for (int u = 0; u < H2; u++) h2_buf[u] = b2[u];
        for (int u = 0; u < H1; u++) {
            float hu = h1_buf[u];
            if (hu == 0.0f) continue;
            for (int v = 0; v < H2; v++) h2_buf[v] += hu * W2[(long)u * H2 + v];
        }
        for (int v = 0; v < H2; v++) if (h2_buf[v] < 0.0f) h2_buf[v] = 0.0f;

        // Output layer
        for (int c = 0; c < C; c++) logits[c] = b3[c];
        for (int v = 0; v < H2; v++) {
            float hv = h2_buf[v];
            if (hv == 0.0f) continue;
            for (int c = 0; c < C; c++) logits[c] += hv * W3[(long)v * C + c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```