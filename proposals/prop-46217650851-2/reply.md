```hypothesis
Family: label-embmlp (embedding MLP). Position-specific byte embeddings (dim=4) concatenated (64-dim) fed into a 32-unit ReLU hidden layer, then 65-class softmax. Captures character interactions better than linear while staying small. If dev accuracy ≤ 0.34, it fails to beat label-linear.
```

```python
"""Embedding MLP for next-character prediction: position-specific embeddings + one ReLU layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x454D424D, d, E, H, C; float32 embeddings[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

# Architecture hyperparameters
E = 4          # embedding dimension per position
H = 32         # hidden layer size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # embeddings: (d, 256, E)
    embeddings = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)
    # W1: (d*E, H), b1: (H,)
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: (H, C), b2: (C,)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [embeddings, W1, b1, W2, b2]
    # Adam state: (m, v) for each param
    state = [(np.zeros_like(p, np.float32), np.zeros_like(p, np.float32)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            X_batch = X_bytes[idx]          # (B, d)
            y_batch = y[idx]                # (B,)
            B = len(idx)

            # Forward pass
            # Embedding lookup: for each position, gather rows
            Z = np.empty((B, d * E), np.float32)
            for j in range(d):
                Z[:, j*E:(j+1)*E] = embeddings[j, X_batch[:, j]]

            A = Z @ W1 + b1                 # (B, H)
            H_act = np.maximum(A, 0)        # ReLU
            logits = H_act @ W2 + b2        # (B, C)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), y_batch] -= 1.0
            dlogits = (probs / B).astype(np.float32)   # (B, C)

            # Backprop
            dW2 = H_act.T @ dlogits                         # (H, C)
            db2 = dlogits.sum(axis=0)                       # (C,)
            dH_act = dlogits @ W2.T                         # (B, H)
            dA = dH_act * (A > 0)                           # (B, H)
            dW1 = Z.T @ dA                                  # (d*E, H)
            db1 = dA.sum(axis=0)                            # (H,)
            dZ = dA @ W1.T                                  # (B, d*E)

            # Embedding gradients
            dembeddings = np.zeros_like(embeddings)
            for j in range(d):
                dZ_j = dZ[:, j*E:(j+1)*E]                   # (B, E)
                # Accumulate gradients for each byte value
                np.add.at(dembeddings[j], X_batch[:, j], dZ_j)

            grads = [dembeddings, dW1, db1, dW2, db2]

            # L2 regularization (skip biases)
            grads[0] += L2 * embeddings
            grads[1] += L2 * W1
            grads[3] += L2 * W2

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Header: magic, d, E, H, C (5 int32)
    header = struct.pack("<5i", 0x454D424D, d, E, H, C)
    # Flatten all float32 arrays in order
    out = header
    out += embeddings.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Embedding MLP inference: ./infer weights.bin in.rec N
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
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || E != 4 || H != 32 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long total_floats = (long)d * 256 * E + (long)d * E * H + H + (long)H * C + C;
    if (nw != 20 + 4 * total_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embeddings = (const float *)(hd + 5);
    const float *W1 = embeddings + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *Z = malloc(sizeof(float) * d * E);
    float *A = malloc(sizeof(float) * H);
    float *H_act = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup and concatenation
        for (int w = 0; w < d * E; w++) Z[w] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *emb = embeddings + ((long)j * 256 + xi[j]) * E;
            for (int e = 0; e < E; e++) Z[j * E + e] = emb[e];
        }

        // Hidden layer: A = Z @ W1 + b1
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int w = 0; w < d * E; w++) sum += Z[w] * W1[(long)w * H + h];
            A[h] = sum;
        }
        // ReLU
        for (int h = 0; h < H; h++) H_act[h] = A[h] > 0.0f ? A[h] : 0.0f;

        // Output layer: logits = H_act @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += H_act[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(Z); free(A); free(H_act); free(logits);
    if (x) free(x);
    free(hd);
    return 0;
}
```