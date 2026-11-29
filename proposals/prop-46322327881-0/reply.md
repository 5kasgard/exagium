```hypothesis
Family: label-emb-mlp (embedding + one-hidden-layer MLP).
Why: Adult has 14 features, each already quantized to 256 bins. One-hot expansion (as in label-linear) creates a wide sparse input; learned embeddings compress each feature to a small dense vector, capturing similarities between bins and reducing parameter count. A single ReLU layer on top adds non-linearity. This should match or exceed label-linear accuracy with similar or lower inference cost because the embedding lookup is a simple gather and the MLP operates on a compact 14*E vector instead of the full one-hot dimension.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or inference cost (Ir/item) ≥ label-linear, the family does not improve on the baseline.
```

```python
"""label-emb-mlp: embedding + one-hidden-layer MLP for tabular classification.
All features are treated as categorical with 256 possible values (0-255).
Train: Adam, L2, fixed seed, single thread. Exports weights for infer.c.
Format: magic(0x454D424D), d, E, H, C; then embeddings[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
E = 8          # embedding size per feature
H = 32         # hidden layer size
SEED = 1
LR = 1e-2
L2 = 1e-5
BATCH = 256
MAX_EPOCHS = 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 14
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Embeddings: (d, 256, E)
    emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)

    # MLP weights
    inp_dim = d * E
    W1 = (rng.normal(0, math.sqrt(2.0 / inp_dim), (inp_dim, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(X_batch):
        # X_batch: (B, d) uint8
        B = X_batch.shape[0]
        # Embedding lookup: (B, d, E)
        e = emb[X_batch]                 # advanced indexing works
        flat = e.reshape(B, inp_dim)     # (B, d*E)
        h = flat @ W1 + b1
        h = np.maximum(h, 0)             # ReLU
        logits = h @ W2 + b2
        return logits, h, flat

    def softmax_cross_entropy_grad(logits, y_batch):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        return probs / B  # gradient w.r.t logits

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, h, flat = forward(Xb)
            g_logits = softmax_cross_entropy_grad(logits, yb)          # (B, C)

            # Gradients for W2, b2
            g_W2 = h.T @ g_logits + L2 * W2
            g_b2 = g_logits.sum(axis=0)

            # Backprop to hidden layer
            g_h = g_logits @ W2.T
            g_h[h <= 0] = 0.0  # ReLU gradient

            # Gradients for W1, b1
            g_W1 = flat.T @ g_h + L2 * W1
            g_b1 = g_h.sum(axis=0)

            # Gradients for embeddings
            g_flat = g_h @ W1.T                          # (B, d*E)
            g_emb_flat = g_flat.reshape(Xb.shape[0], d, E)  # (B, d, E)
            g_emb = np.zeros_like(emb)
            np.add.at(g_emb, Xb, g_emb_flat)             # accumulate over batch
            g_emb += L2 * emb

            grads = [g_emb, g_W1, g_b1, g_W2, g_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    magic = 0x454D424D  # 'EMBM'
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
/* label-emb-mlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (0 or 1). */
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
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d <= 0 || E <= 0 || H <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L
                  + (long)d * 256 * E
                  + (long)d * E * H
                  + H
                  + (long)H * C
                  + C;
    if (nw != 4 * expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, 4*expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += (long)d * 256 * E;
    const float *W1 = p; p += (long)d * E * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings into hidden pre-activation buffer (size d*E)
        // We'll accumulate directly into hidden layer input: hidden = sum_j emb[j][xi[j]] * W1 + b1
        // But W1 is (d*E) x H. We can do: for each feature j, for each e in 0..E-1, add emb[j][xi[j]][e] * W1[j*E + e][h]
        // Simpler: materialize concatenated embedding vector of size d*E, then matvec with W1.
        // Since d*E is small (14*8=112), we can do a temporary array.
        float concat[112];  // max d*E = 14*8 = 112, but we allocate dynamically? Use VLA.
        // Actually d and E are known at runtime, but small. Use stack allocation with max possible.
        // We'll compute max_concat = d * E; but to be safe, we can allocate on heap once.
        // Let's allocate once outside loop.
        // We'll move concat allocation outside.
        // For now, assume d*E <= 256 (true for our hyperparams).
        float *concat_ptr = (float *)alloca((size_t)d * E * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(concat_ptr + j * E, e, E * sizeof(float));
        }

        // hidden = concat * W1 + b1, then ReLU
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int k_in = 0; k_in < d * E; k_in++) {
                sum += concat_ptr[k_in] * W1[(long)k_in * H + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // scores = hidden * W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[(long)h * C + c];
            }
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```