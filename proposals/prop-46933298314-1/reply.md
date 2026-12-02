```hypothesis
Family: label-embed-mlp (position-specific character embeddings + one hidden ReLU layer).
Why: Fixed-window character prediction benefits from distributed representations that capture similarity between characters and positional context. Position-specific embeddings (16 * 256 * 32) model positional n-gram statistics without the sparsity of one-hot linear models. A 256-unit hidden layer adds non-linear interaction capacity while keeping inference fast (two matrix multiplies per item).
Failure: Dev accuracy ≤ 0.5157 (label-kn) or inference cost > 2× label-linear.
```

```python
import json
import math
import struct
import sys

import numpy as np

# Hyperparameters
E = 32          # embedding dimension per position
H = 256         # hidden layer size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 16
    C = card["classes"]         # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    embeddings = []
    for _ in range(d):
        emb = rng.normal(0, 0.01, size=(256, E)).astype(np.float32)
        embeddings.append(emb)

    W1 = rng.normal(0, math.sqrt(2.0 / (d * E)), size=(d * E, H)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H), size=(H, C)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = embeddings + [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb = X[idx]
            yb = y[idx]
            B = len(yb)

            # Forward
            hidden_batch = np.tile(b1, (B, 1))
            emb_batch = []
            for j in range(d):
                emb_j = embeddings[j][Xb[:, j]]
                emb_batch.append(emb_j)
                W1_j = W1[j*E:(j+1)*E, :]
                hidden_batch += emb_j @ W1_j
            hidden_batch = np.maximum(hidden_batch, 0)
            logits = hidden_batch @ W2 + b2

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = probs / B

            # Backward
            dW2 = hidden_batch.T @ dlogits + L2 * W2
            db2 = dlogits.sum(axis=0)

            dhidden = dlogits @ W2.T
            dhidden *= (hidden_batch > 0)

            db1 = dhidden.sum(axis=0)

            dW1 = np.zeros_like(W1)
            demb = [np.zeros_like(emb) for emb in embeddings]
            for j in range(d):
                emb_j = emb_batch[j]
                W1_j = W1[j*E:(j+1)*E, :]
                dW1_j = emb_j.T @ dhidden + L2 * W1_j
                dW1[j*E:(j+1)*E, :] = dW1_j
                demb_j = dhidden @ W1_j.T
                np.add.at(demb[j], Xb[:, j], demb_j)

            grads = demb + [dW1, db1, dW2, db2]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = struct.pack("<5i", 0x454D4231, d, E, H, C)
    for j in range(d):
        out += embeddings[j].astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    if (d != 16 || E != 32 || H != 256 || C != 65) {
        fprintf(stderr, "unexpected dimensions: d=%d E=%d H=%d C=%d\n", d, E, H, C);
        return 3;
    }
    long expected = 20L + 4L * ((long)d * 256 * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) {
        fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected);
        return 3;
    }

    const float *embeddings = (const float *)(hd + 5);
    const float *W1 = embeddings + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(hidden, b1, sizeof(float) * H);

        for (int j = 0; j < d; j++) {
            unsigned char c = xi[j];
            const float *emb = embeddings + ((long)j * 256 + c) * E;
            const float *W1_block = W1 + (long)j * E * H;
            for (int h = 0; h < H; h++) {
                float sum = 0.0f;
                for (int e = 0; e < E; e++) {
                    sum += emb[e] * W1_block[e * H + h];
                }
                hidden[h] += sum;
            }
        }

        for (int h = 0; h < H; h++) {
            if (hidden[h] < 0.0f) hidden[h] = 0.0f;
        }

        memcpy(logits, b2, sizeof(float) * C);
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            const float *W2_row = W2 + (long)h * C;
            for (int c = 0; c < C; c++) {
                logits[c] += hv * W2_row[c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(hidden);
    free(logits);
    return 0;
}
```