```hypothesis
A two-hidden-layer MLP with folded per-pixel lookup tables (label-mlp2l2). The first layer maps each of the 64 ordinal pixels to a 32-dim vector via a 256x32 table, giving a fast sparse first layer. Two ReLU layers (32->16->10) add non-linearity while keeping inference cheap: ~64*32 + 32*16 + 16*10 ≈ 2.7k FLOPs/item. This should beat label-gbdt (0.9791) by capturing pixel interactions better than a linear model, and be faster than label-gbdt's 41k Ir/item. Failure: if dev accuracy ≤ 0.9791 or Ir/item ≥ 41743.
```

```python
"""label-mlp2l2: two-hidden-layer MLP with per-pixel lookup tables.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Architecture (tuned on validation split)
H1, H2 = 32, 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

MAGIC = 0x4D4C5032  # 'MLP2' little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def relu(x):
    return np.maximum(x, 0, dtype=np.float32)

def softmax_cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,)
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return (probs / B).astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]

    # Build per-pixel z-score encodings (256, 1) for ordinal features
    enc = []
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        enc.append(((np.arange(256) - mu) / sd)[:, None].astype(np.float32))  # (256,1)

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # T: list of d arrays (256, H1) folded first-layer weights
    T = [rng.uniform(-1, 1, (256, H1)).astype(np.float32) * math.sqrt(6.0 / 256) for _ in range(d)]
    b1 = np.zeros(H1, np.float32)
    W2 = rng.uniform(-1, 1, (H1, H2)).astype(np.float32) * math.sqrt(6.0 / H1)
    b2 = np.zeros(H2, np.float32)
    W3 = rng.uniform(-1, 1, (H2, C)).astype(np.float32) * math.sqrt(6.0 / H2)
    b3 = np.zeros(C, np.float32)

    params = [T, b1, W2, b2, W3, b3]
    # Adam state: for each param array, (m, v)
    state = []
    for p in params:
        if isinstance(p, list):
            state.append([(np.zeros_like(arr), np.zeros_like(arr)) for arr in p])
        else:
            state.append((np.zeros_like(p), np.zeros_like(p)))

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = X[idx]          # (B, d) uint8
            yy = y[idx]         # (B,)

            # Forward
            # Layer 1: sum_j T[j][z[:,j], :] + b1
            acc = np.zeros((len(idx), H1), np.float32)
            for j in range(d):
                acc += T[j][z[:, j]]
            acc += b1
            h1 = relu(acc)

            # Layer 2
            acc2 = h1 @ W2 + b2
            h2 = relu(acc2)

            # Layer 3
            logits = h2 @ W3 + b3

            # Loss gradient
            g3 = softmax_cross_entropy_grad(logits, yy)   # (B, C)

            # Backprop layer 3
            gW3 = h2.T @ g3 + L2 * W3
            gb3 = g3.sum(axis=0)
            gh2 = g3 @ W3.T

            # Backprop layer 2 ReLU
            gh2 *= (acc2 > 0).astype(np.float32)
            gW2 = h1.T @ gh2 + L2 * W2
            gb2 = gh2.sum(axis=0)
            gh1 = gh2 @ W2.T

            # Backprop layer 1 ReLU
            gh1 *= (acc > 0).astype(np.float32)
            gb1 = gh1.sum(axis=0)
            # gT: for each pixel j, scatter-add gh1[b] to T[j][z[b,j]]
            gT = [np.zeros_like(T[j]) for j in range(d)]
            for j in range(d):
                np.add.at(gT[j], z[:, j], gh1)
            for j in range(d):
                gT[j] += L2 * T[j]

            # Adam update
            t += 1
            # Update T (list)
            for j in range(d):
                m, v = state[0][j]
                m *= 0.9; m += 0.1 * gT[j]
                v *= 0.999; v += 0.001 * gT[j] * gT[j]
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                T[j] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            # Update b1
            m, v = state[1]
            m *= 0.9; m += 0.1 * gb1
            v *= 0.999; v += 0.001 * gb1 * gb1
            b1 -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            # Update W2
            m, v = state[2]
            m *= 0.9; m += 0.1 * gW2
            v *= 0.999; v += 0.001 * gW2 * gW2
            W2 -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            # Update b2
            m, v = state[3]
            m *= 0.9; m += 0.1 * gb2
            v *= 0.999; v += 0.001 * gb2 * gb2
            b2 -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            # Update W3
            m, v = state[4]
            m *= 0.9; m += 0.1 * gW3
            v *= 0.999; v += 0.001 * gW3 * gW3
            W3 -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            # Update b3
            m, v = state[5]
            m *= 0.9; m += 0.1 * gb3
            v *= 0.999; v += 0.001 * gb3 * gb3
            b3 -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export weights: magic, d, H1, H2, C, then T (d*256*H1), b1 (H1), W2 (H1*H2), b2 (H2), W3 (H2*C), b3 (C)
    out = struct.pack("<5i", MAGIC, d, H1, H2, C)
    for j in range(d):
        out += T[j].astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-mlp2l2 infer.c: two-hidden-layer MLP with per-pixel lookup tables.
 * ./infer weights.bin in.rec N
 * Input record: 64 bytes (pixels). Output record: 1 byte (class 0-9). */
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
    if (nw < 20 || hd[0] != 0x4D4C5032) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20
        + (size_t)d * 256 * H1 * sizeof(float)
        + (size_t)H1 * sizeof(float)
        + (size_t)H1 * H2 * sizeof(float)
        + (size_t)H2 * sizeof(float)
        + (size_t)H2 * C * sizeof(float)
        + (size_t)C * sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *T = p; p += (size_t)d * 256 * H1;
    const float *b1 = p; p += H1;
    const float *W2 = p; p += (size_t)H1 * H2;
    const float *b2 = p; p += H2;
    const float *W3 = p; p += (size_t)H2 * C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Layer 1: h1 = relu( sum_j T[j][xi[j]] + b1 )
        for (int u = 0; u < H1; u++) h1[u] = b1[u];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((size_t)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) h1[u] += t[u];
        }
        for (int u = 0; u < H1; u++) if (h1[u] < 0.0f) h1[u] = 0.0f;

        // Layer 2: h2 = relu( h1 @ W2 + b2 )
        for (int v = 0; v < H2; v++) {
            float sum = b2[v];
            for (int u = 0; u < H1; u++) sum += h1[u] * W2[(size_t)u * H2 + v];
            h2[v] = sum > 0.0f ? sum : 0.0f;
        }

        // Layer 3: logits = h2 @ W3 + b3
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int v = 0; v < H2; v++) sum += h2[v] * W3[(size_t)v * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```