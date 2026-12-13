```hypothesis
We propose "label-embedmlp": a two-hidden-layer MLP with per-position character embeddings (16 positions × 32 dims) instead of one-hot tables. Distributed embeddings capture character similarities and allow richer interactions across the 16-byte context, which should close the gap to Kneser-Ney (0.5157) by learning subword patterns that fixed n-grams miss. If dev accuracy stays ≤ 0.5157, the hypothesis that embeddings + depth beat smoothed n-grams on this data is falsified.
```

```python
"""label-embedmlp: per-position embeddings + 2 ReLU layers.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Architecture
E = 32          # embedding dimension per position
H1 = 256        # first hidden layer
H2 = 128        # second hidden layer
# Training hyperparameters
SEED = 1
LR = 1e-3
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
L2 = 1e-5
BATCH = 128
SAMPLES = 600000
MAX_EPOCHS = 100
MAGIC = 0x4C42454D  # 'L','B','E','M' little-endian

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

    # Parameters
    emb = [rng.normal(0, 0.01, (256, E)).astype(np.float32) for _ in range(d)]
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * E)), (H1, d * E))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H2, H1))).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.normal(0, math.sqrt(2.0 / H2), (C, H2))).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = emb + [W1, b1, W2, b2, W3, b3]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = xb.shape[0]

            # Forward
            emb_cat = np.concatenate([emb[pos][xb[:, pos]] for pos in range(d)], axis=1)  # (B, d*E)
            h1_pre = emb_cat @ W1.T + b1
            h1 = np.maximum(h1_pre, 0)
            h2_pre = h1 @ W2.T + b2
            h2 = np.maximum(h2_pre, 0)
            logits = h2 @ W3.T + b3

            # Loss & output gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B

            # Backward
            grad_W3 = grad_logits.T @ h2
            grad_b3 = grad_logits.sum(axis=0)

            grad_h2 = grad_logits @ W3
            grad_h2[h2_pre <= 0] = 0

            grad_W2 = grad_h2.T @ h1
            grad_b2 = grad_h2.sum(axis=0)

            grad_h1 = grad_h2 @ W2
            grad_h1[h1_pre <= 0] = 0

            grad_W1 = grad_h1.T @ emb_cat
            grad_b1 = grad_h1.sum(axis=0)

            grad_emb_cat = grad_h1 @ W1  # (B, d*E)
            grad_emb_split = grad_emb_cat.reshape(B, d, E)

            grads = []
            for pos in range(d):
                g = np.zeros_like(emb[pos])
                np.add.at(g, xb[:, pos], grad_emb_split[:, pos, :])
                grads.append(g)
            grads += [grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]

            # L2 on weights (not embeddings or biases)
            grads[16] += L2 * W1   # W1 index 16
            grads[18] += L2 * W2   # W2 index 18
            grads[20] += L2 * W3   # W3 index 20

            t += 1
            for p, g, (m, v) in zip(params, grads, state):
                m *= BETA1; m += (1 - BETA1) * g
                v *= BETA2; v += (1 - BETA2) * g * g
                m_hat = m / (1 - BETA1 ** t)
                v_hat = v / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Save weights: magic, d, E, H1, H2, C; then all arrays in order (float32 LE)
    header = struct.pack("<5i", MAGIC, d, E, H1, H2, C)
    body = bytearray()
    for arr in params:
        body.extend(arr.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-embedmlp inference: ./infer weights.bin in.rec N
 * Input: 16-byte records. Output: 1-byte class records.
 * Weights layout (little-endian):
 *   int32 magic, d, E, H1, H2, C
 *   float32 emb[d][256][E]
 *   float32 W1[H1][d*E], b1[H1]
 *   float32 W2[H2][H1], b2[H2]
 *   float32 W3[C][H2], b3[C] */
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
    if (nw < 24 || hd[0] != 0x4C42454D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (d != 16 || C < 1 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 24L
        + (long)d * 256 * E
        + (long)H1 * d * E + H1
        + (long)H2 * H1 + H2
        + (long)C * H2 + C;
    if (nw != expected * 4 + 24) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *emb = p; p += (long)d * 256 * E;
    const float *W1 = p; p += (long)H1 * d * E;
    const float *b1 = p; p += H1;
    const float *W2 = p; p += (long)H2 * H1;
    const float *b2 = p; p += H2;
    const float *W3 = p; p += (long)C * H2;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb_cat = malloc((long)d * E * sizeof(float));
    float *h1 = malloc((long)H1 * sizeof(float));
    float *h2 = malloc((long)H2 * sizeof(float));
    float *logits = malloc((long)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int pos_i = 0; pos_i < d; pos_i++) {
            const float *e = emb + ((long)pos_i * 256 + xi[pos_i]) * E;
            memcpy(emb_cat + (long)pos_i * E, e, E * sizeof(float));
        }

        // Layer 1: h1 = relu(emb_cat * W1^T + b1)
        for (int j = 0; j < H1; j++) {
            float sum = b1[j];
            const float *w = W1 + (long)j * d * E;
            for (int k = 0; k < d * E; k++) sum += emb_cat[k] * w[k];
            h1[j] = sum > 0 ? sum : 0;
        }

        // Layer 2: h2 = relu(h1 * W2^T + b2)
        for (int j = 0; j < H2; j++) {
            float sum = b2[j];
            const float *w = W2 + (long)j * H1;
            for (int k = 0; k < H1; k++) sum += h1[k] * w[k];
            h2[j] = sum > 0 ? sum : 0;
        }

        // Output: logits = h2 * W3^T + b3
        for (int j = 0; j < C; j++) {
            float sum = b3[j];
            const float *w = W3 + (long)j * H2;
            for (int k = 0; k < H2; k++) sum += h2[k] * w[k];
            logits[j] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```