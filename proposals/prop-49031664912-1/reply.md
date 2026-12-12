```hypothesis
Family: label-femlp (factorized-embedding MLP). Each byte value gets two small embeddings (U, V) combined by element-wise product, plus a positional embedding. This factorization captures pairwise byte interactions with fewer parameters than full one-hot, which suits the 16-byte context and 65-class character prediction. A single ReLU hidden layer then maps to logits. If it fails to beat label-kn (0.5157), dev accuracy will stay ≤0.45 with similar cost to label-mlp16.
```
```python
"""Factorized-embedding MLP for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: 16 positions, each byte -> element-wise product of two 32-d embeddings + positional 32-d embedding.
Concatenated (512-d) -> ReLU hidden layer (128) -> 65 logits. Adam lr=3e-3, L2=1e-4, batch 64, epochs ≤100.
Weights file: magic 0x46454D31, d=16, E=32, H=128, C=65; float32 little-endian arrays U[256*E], V[256*E], P[16*E], W1[512*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
E, H = 32, 128  # embedding dim, hidden dim
MAGIC = 0x46454D31  # 'FEM1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,)
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits, dtype=np.float32)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B  # (B, C)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]  # 16
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Xavier init for embeddings
    scale = math.sqrt(6.0 / (256 + E))
    U = rng.uniform(-scale, scale, (256, E)).astype(np.float32)
    V = rng.uniform(-scale, scale, (256, E)).astype(np.float32)
    P = rng.uniform(-scale, scale, (d, E)).astype(np.float32)
    # Hidden layer
    scale1 = math.sqrt(6.0 / (d * E + H))
    W1 = rng.uniform(-scale1, scale1, (d * E, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # Output layer
    scale2 = math.sqrt(6.0 / (H + C))
    W2 = rng.uniform(-scale2, scale2, (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [U, V, P, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]  # (B, 16)
            yb = y[idx]  # (B,)
            B = len(yb)

            # Forward
            # Embeddings: for each position, (U[x] * V[x]) + P[pos]
            emb = np.zeros((B, d * E), np.float32)
            for j in range(d):
                u = U[xb[:, j]]  # (B, E)
                v = V[xb[:, j]]
                p = P[j]         # (E,)
                emb[:, j*E:(j+1)*E] = u * v + p
            hidden = emb @ W1 + b1
            hidden_relu = np.maximum(hidden, 0, dtype=np.float32)
            logits = hidden_relu @ W2 + b2

            # Loss gradient
            g_logits = softmax_cross_entropy_grad(logits, yb)  # (B, C)

            # Backward
            g_W2 = hidden_relu.T @ g_logits + L2 * W2
            g_b2 = g_logits.sum(axis=0)
            g_hidden_relu = g_logits @ W2.T
            g_hidden = g_hidden_relu * (hidden > 0)
            g_W1 = emb.T @ g_hidden + L2 * W1
            g_b1 = g_hidden.sum(axis=0)
            g_emb = g_hidden @ W1.T  # (B, d*E)

            # Gradients for embeddings
            g_U = np.zeros_like(U)
            g_V = np.zeros_like(V)
            g_P = np.zeros_like(P)
            for j in range(d):
                ej = g_emb[:, j*E:(j+1)*E]  # (B, E)
                xj = xb[:, j]               # (B,)
                u = U[xj]
                v = V[xj]
                # d/dU = ej * v, d/dV = ej * u
                np.add.at(g_U, xj, ej * v)
                np.add.at(g_V, xj, ej * u)
                g_P[j] += ej.sum(axis=0)

            grads = [g_U, g_V, g_P, g_W1, g_b1, g_W2, g_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = struct.pack("<5i", MAGIC, d, E, H, C)
    for arr in params:
        out += arr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorized-embedding MLP inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte (class index 0..64).
 * Weights format: magic 0x46454D31, d=16, E=32, H=128, C=65;
 * float32 arrays U[256*E], V[256*E], P[d*E], W1[d*E*H], b1[H], W2[H*C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x46454D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || E != 32 || H != 128 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + 4L * ((256L + 256L + d) * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *U = p; p += 256 * E;
    const float *V = p; p += 256 * E;
    const float *P = p; p += d * E;
    const float *W1 = p; p += (long)d * E * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Build concatenated embedding
        for (int j = 0; j < d; j++) {
            unsigned char b = xi[j];
            const float *u = U + b * E;
            const float *v = V + b * E;
            const float *pj = P + j * E;
            float *ej = emb + j * E;
            for (int e = 0; e < E; e++) ej[e] = u[e] * v[e] + pj[e];
        }

        // Hidden layer: ReLU(emb * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int e = 0; e < d * E; e++) sum += emb[e] * W1[(long)e * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output logits
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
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