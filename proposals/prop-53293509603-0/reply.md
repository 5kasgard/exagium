```hypothesis
We propose "label-embmlp", a two-layer MLP with per-feature learned embeddings (E=16). Each of the 14 input bytes indexes a 256×E embedding table; concatenated embeddings (224-d) feed into hidden layers of 128 and 64 ReLU units before a 2-class output. This captures non-linear feature interactions and category similarities better than one-hot linear models, while remaining far cheaper than GBT at inference. If dev accuracy ≤ 0.8664 (label-gbdt) or instructions/item ≥ 7570, the hypothesis fails.
```
```python
"""label-embmlp: Embedding MLP for tabular classification.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 12345), single thread, stdlib+numpy only.
Architecture: per-feature 256xE embeddings -> concat -> ReLU(H1) -> ReLU(H2) -> linear(C).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: magic 0x454D424D, d,E,H1,H2,C; float32 embeddings[d][256][E], W1[d*E][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
E = 16          # embedding size per feature
H1 = 128        # first hidden layer size
H2 = 64         # second hidden layer size
SEED = 12345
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize embeddings: d x 256 x E
    emb = rng.normal(0, math.sqrt(2.0 / (256 + E)), size=(d, 256, E)).astype(np.float32)

    # MLP weights
    fan_in = d * E
    W1 = rng.normal(0, math.sqrt(2.0 / fan_in), size=(fan_in, H1)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H1), size=(H1, H2)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = rng.normal(0, math.sqrt(2.0 / H2), size=(H2, C)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2, W3, b3]
    # Adam state: m, v for each parameter array
    state = [(np.zeros_like(p, np.float32), np.zeros_like(p, np.float32)) for p in params]

    def forward(X_batch):
        # X_batch: (m, d) uint8
        m = X_batch.shape[0]
        # Gather embeddings
        concat = np.empty((m, fan_in), np.float32)
        for j in range(d):
            concat[:, j*E:(j+1)*E] = emb[j, X_batch[:, j]]
        h1 = np.maximum(concat @ W1 + b1, 0, dtype=np.float32)
        h2 = np.maximum(h1 @ W2 + b2, 0, dtype=np.float32)
        logits = h2 @ W3 + b3
        return concat, h1, h2, logits

    def loss_grad(logits, y_batch):
        m = logits.shape[0]
        # Softmax cross-entropy gradient
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(m), y_batch] -= 1.0
        return probs / m  # (m, C)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            concat, h1, h2, logits = forward(Xb)
            g = loss_grad(logits, yb)  # (m, C)

            # Backprop
            # Output layer
            gW3 = h2.T @ g + L2 * W3
            gb3 = g.sum(axis=0)
            gh2 = g @ W3.T * (h2 > 0)

            # Hidden layer 2
            gW2 = h1.T @ gh2 + L2 * W2
            gb2 = gh2.sum(axis=0)
            gh1 = gh2 @ W2.T * (h1 > 0)

            # Hidden layer 1
            gW1 = concat.T @ gh1 + L2 * W1
            gb1 = gh1.sum(axis=0)
            gconcat = gh1 @ W1.T

            # Embeddings gradient
            gemb = np.zeros_like(emb)
            for j in range(d):
                # gconcat[:, j*E:(j+1)*E] has shape (m, E)
                # Xb[:, j] has indices in 0..255
                np.add.at(gemb[j], Xb[:, j], gconcat[:, j*E:(j+1)*E])
            gemb += L2 * emb

            grads = [gemb, gW1, gb1, gW2, gb2, gW3, gb3]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_adam, v_adam = state[i]
                m_adam *= 0.9; m_adam += 0.1 * gr
                v_adam *= 0.999; v_adam += 0.001 * gr * gr
                m_hat = m_adam / (1 - 0.9 ** t)
                v_hat = v_adam / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Header: magic, d, E, H1, H2, C (6 int32)
    header = struct.pack("<6i", 0x454D424D, d, E, H1, H2, C)
    # Flatten all arrays in order
    out = header
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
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
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte (class 0 or 1). */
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
    if (nw < 24 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (C != 2 || d != 14 || E != 16 || H1 != 128 || H2 != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long fan_in = (long)d * E;
    long expected = 24 +
        4L * d * 256 * E +
        4L * fan_in * H1 + 4L * H1 +
        4L * H1 * H2 + 4L * H2 +
        4L * H2 * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *emb = p; p += d * 256 * E;
    const float *W1 = p; p += fan_in * H1;
    const float *b1 = p; p += H1;
    const float *W2 = p; p += H1 * H2;
    const float *b2 = p; p += H2;
    const float *W3 = p; p += H2 * C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float concat[224];   // d*E = 14*16 = 224
    float h1_arr[128];
    float h2_arr[64];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            for (int e_idx = 0; e_idx < E; e_idx++)
                concat[j * E + e_idx] = e[e_idx];
        }

        // Hidden layer 1: ReLU(concat * W1 + b1)
        for (int h = 0; h < H1; h++) {
            float acc = b1[h];
            for (int f = 0; f < fan_in; f++)
                acc += concat[f] * W1[(long)f * H1 + h];
            h1_arr[h] = acc > 0.0f ? acc : 0.0f;
        }

        // Hidden layer 2: ReLU(h1 * W2 + b2)
        for (int h = 0; h < H2; h++) {
            float acc = b2[h];
            for (int u = 0; u < H1; u++)
                acc += h1_arr[u] * W2[(long)u * H2 + h];
            h2_arr[h] = acc > 0.0f ? acc : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float acc = b3[c];
            for (int h = 0; h < H2; h++)
                acc += h2_arr[h] * W3[(long)h * C + c];
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```