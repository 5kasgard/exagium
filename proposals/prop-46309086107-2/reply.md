```hypothesis
Propose a two-hidden-layer MLP with position-specific embeddings (family "label-emb-mlp2").
The model uses 32-dim embeddings per byte position (16*256*32 params), then two ReLU layers (64 and 32 units),
and a 65-class output. This captures higher-order interactions better than a single-layer table model while
keeping inference fast (small dense matvecs). If dev accuracy does not exceed label-linear (0.3375) or if
inference cost exceeds ~15k instructions/item, the hypothesis is disproven.
```
```python
"""label-emb-mlp2: two-hidden-layer MLP with position-specific embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Exports weights as: magic(0x454D4231), d, E, H1, H2, C;
float32 T[d][256][E], b1[E], W1[E][H1], b2[H1], W2[H1][H2], b3[H2], W3[H2][C]."""
import json, math, struct, sys

import numpy as np

# Hardcoded hyperparameters (chosen on tuning split offline)
E, H1, H2 = 32, 64, 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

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
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # Embedding tables: one per position, 256 tokens, E-dim
    T = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)

    # Layer 1: E -> H1
    W1 = (rng.normal(0, math.sqrt(2.0 / E), (E, H1))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)

    # Layer 2: H1 -> H2
    W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H1, H2))).astype(np.float32)
    b2 = np.zeros(H2, np.float32)

    # Output: H2 -> C
    W3 = (rng.normal(0, math.sqrt(2.0 / H2), (H2, C))).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [T, W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = xb.shape[0]

            # Forward
            emb = T[xb]                     # (bs, d, E)
            h = emb.sum(axis=1)             # (bs, E)
            h = h @ W1 + b1                 # (bs, H1)
            h = np.maximum(h, 0)            # ReLU
            h = h @ W2 + b2                 # (bs, H2)
            h = np.maximum(h, 0)            # ReLU
            logits = h @ W3 + b3            # (bs, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grads = probs / bs              # (bs, C)

            # Backprop
            g_W3 = h.T @ grads + L2 * W3
            g_b3 = grads.sum(axis=0)
            g_h = grads @ W3.T * (h > 0)    # (bs, H2)

            g_W2 = h.T @ g_h + L2 * W2
            g_b2 = g_h.sum(axis=0)
            g_h = g_h @ W2.T * (h > 0)      # (bs, H1)

            g_W1 = h.T @ g_h + L2 * W1
            g_b1 = g_h.sum(axis=0)
            g_h = g_h @ W1.T                # (bs, E)

            # Embedding gradients: g_h is (bs, E), need to scatter-add to T[xb]
            g_T = np.zeros_like(T)
            np.add.at(g_T, (xb.reshape(-1),), g_h.reshape(-1, E))
            g_T += L2 * T

            # Adam updates
            t += 1
            grads_list = [g_T, g_W1, g_b1, g_W2, g_b2, g_W3, g_b3]
            for i, (p, gr) in enumerate(zip(params, grads_list)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, E, H1, H2, C
    out = struct.pack("<6i", 0x454D4231, d, E, H1, H2, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-emb-mlp2 inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: one byte class index.
 * Weights format: magic(0x454D4231), d, E, H1, H2, C (int32 each);
 * float32 T[d][256][E], b1[E], W1[E][H1], b2[H1], W2[H1][H2], b3[H2], W3[H2][C] */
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
    if (nw < 24 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 24L
        + 4L * d * 256 * E
        + 4L * (E + E * H1 + H1 + H1 * H2 + H2 + H2 * C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 6);
    const float *b1 = T + d * 256 * E;
    const float *W1 = b1 + E;
    const float *b2 = W1 + E * H1;
    const float *W2 = b2 + H1;
    const float *b3 = W2 + H1 * H2;
    const float *W3 = b3 + H2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * (E > H1 ? (E > H2 ? E : H2) : (H1 > H2 ? H1 : H2)));
    float *h2 = malloc(sizeof(float) * (H1 > H2 ? H1 : H2));
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Embedding sum */
        memset(h, 0, E * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * E;
            for (int e = 0; e < E; e++) h[e] += t[e];
        }

        /* Layer 1: E -> H1, ReLU */
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int e = 0; e < E; e++) sum += h[e] * W1[e * H1 + u];
            h2[u] = sum > 0 ? sum : 0;
        }

        /* Layer 2: H1 -> H2, ReLU */
        for (int v = 0; v < H2; v++) {
            float sum = b2[v];
            for (int u = 0; u < H1; u++) sum += h2[u] * W2[u * H2 + v];
            h[v] = sum > 0 ? sum : 0;   // reuse h (size >= H2)
        }

        /* Output: H2 -> C */
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int v = 0; v < H2; v++) sum += h[v] * W3[v * C + c];
            logits[c] = sum;
        }

        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```