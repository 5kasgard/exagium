```hypothesis
Family: label-ffn (two-layer feedforward network with positional byte embeddings).
Why: Character-level language modeling benefits from distributed representations that capture similarity between characters and longer-range interactions via hidden layers. A two-layer MLP (128 units each) with 32-dim positional embeddings provides sufficient capacity to model n-gram statistics and beyond, while remaining fast at inference (pure matrix multiplies with ReLU).
Failure: If dev accuracy ≤ 0.5157 (label-kn) or inference cost > 2× label-linear.
```

```python
"""label-ffn: two-layer feedforward network with positional embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, numpy only.
Architecture: 16 positions × 256 bytes → 32-dim embeddings → concat (512) → Linear(512,128) → ReLU → Linear(128,128) → ReLU → Linear(128,65).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=100 (max). Weights exported as float32 binary."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
E = 32          # embedding dimension per position
H1 = 128        # first hidden layer size
H2 = 128        # second hidden layer size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
MAGIC = 0x46464E01  # 'FFN1'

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

    # Embeddings: [d, 256, E]
    emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)

    # Weights for two hidden layers + output
    # He initialization for ReLU
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H1))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H1, H2))).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.normal(0, math.sqrt(2.0 / H2), (H2, C))).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2, W3, b3]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # [B, d]
            yb = y[idx]          # [B]

            # Forward
            # Embedding lookup: [B, d, E]
            emb_x = emb[np.arange(d)[None, :], xb]   # [B, d, E]
            x = emb_x.reshape(len(idx), d * E)       # [B, d*E]

            h1 = x @ W1 + b1
            h1_relu = np.maximum(h1, 0)
            h2 = h1_relu @ W2 + b2
            h2_relu = np.maximum(h2, 0)
            logits = h2_relu @ W3 + b3               # [B, C]

            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = (probs / len(yb)).astype(np.float32)   # [B, C]

            # Backprop
            grad_W3 = h2_relu.T @ grad_logits + L2 * W3
            grad_b3 = grad_logits.sum(axis=0)
            grad_h2_relu = grad_logits @ W3.T
            grad_h2 = grad_h2_relu * (h2 > 0)
            grad_W2 = h1_relu.T @ grad_h2 + L2 * W2
            grad_b2 = grad_h2.sum(axis=0)
            grad_h1_relu = grad_h2 @ W2.T
            grad_h1 = grad_h1_relu * (h1 > 0)
            grad_W1 = x.T @ grad_h1 + L2 * W1
            grad_b1 = grad_h1.sum(axis=0)
            # Embedding gradients: [d, 256, E]
            grad_x = grad_h1 @ W1.T                     # [B, d*E]
            grad_emb_x = grad_x.reshape(len(idx), d, E) # [B, d, E]
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, (np.arange(d)[None, :], xb), grad_emb_x)
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Order: emb[d,256,E], W1[d*E,H1], b1[H1], W2[H1,H2], b2[H2], W3[H2,C], b3[C]
    out = struct.pack("<6i", MAGIC, d, E, H1, H2, C)
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes() + b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-ffn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weight format (little-endian):
 *   int32 magic (0x46464E01), d, E, H1, H2, C
 *   float32 emb[d][256][E]
 *   float32 W1[d*E][H1], b1[H1]
 *   float32 W2[H1][H2], b2[H2]
 *   float32 W3[H2][C], b3[C] */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x46464E01) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (d != 16 || C != 65 || E <= 0 || H1 <= 0 || H2 <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    // Expected weight size in bytes
    long expected = 24
        + 4L * d * 256 * E
        + 4L * (d * E * H1 + H1)
        + 4L * (H1 * H2 + H2)
        + 4L * (H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *emb = p; p += d * 256 * E;
    const float *W1 = p; p += d * E * H1;
    const float *b1 = p; p += H1;
    const float *W2 = p; p += H1 * H2;
    const float *b2 = p; p += H2;
    const float *W3 = p; p += H2 * C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *emb_concat = malloc(sizeof(float) * d * E);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);
    if (!emb_concat || !h1 || !h2 || !logits) { fprintf(stderr, "OOM\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup + concat
        for (int j = 0; j < d; j++) {
            const float *e = emb + (j * 256 + xi[j]) * E;
            memcpy(emb_concat + j * E, e, E * sizeof(float));
        }

        // h1 = ReLU(emb_concat @ W1 + b1)
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += emb_concat[v] * W1[v * H1 + u];
            h1[u] = sum > 0 ? sum : 0;
        }

        // h2 = ReLU(h1 @ W2 + b2)
        for (int u = 0; u < H2; u++) {
            float sum = b2[u];
            for (int v = 0; v < H1; v++) sum += h1[v] * W2[v * H2 + u];
            h2[u] = sum > 0 ? sum : 0;
        }

        // logits = h2 @ W3 + b3
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int u = 0; u < H2; u++) sum += h2[u] * W3[u * C + c];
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