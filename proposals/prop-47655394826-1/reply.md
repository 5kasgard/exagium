```hypothesis
A two-layer MLP with shared character embeddings (label-mlp2) should capture longer-range dependencies than fixed-order n-grams. By learning distributed representations and non-linear interactions across all 16 positions, it can generalize better than Kneser-Ney's explicit backoff. If dev accuracy does not exceed 0.5157, the model likely lacks the inductive bias of smoothing and variable context length that makes Kneser-Ney strong on small data.
```
```python
"""label-mlp2: two-hidden-layer MLP with shared embeddings for 16-byte context.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Weights format: magic 0x4D4C5032, d=16, E=64, H1=256, H2=128, C=65;
float32 arrays in order: emb[65*E], W1[(d*E)*H1], b1[H1], W2[H1*H2], b2[H2], W3[H2*C], b3[C]."""
import json, math, struct, sys

import numpy as np

E, H1, H2 = 64, 256, 128
SEED, LR, L2, BATCH, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,) int
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16 and C == 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]

    rng = np.random.default_rng(SEED)
    # He initialization for ReLU
    emb = (rng.standard_normal((65, E), dtype=np.float32) * math.sqrt(2.0 / 65)).astype(np.float32)
    W1 = (rng.standard_normal((d * E, H1), dtype=np.float32) * math.sqrt(2.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.standard_normal((H1, H2), dtype=np.float32) * math.sqrt(2.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.standard_normal((H2, C), dtype=np.float32) * math.sqrt(2.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2, W3, b3]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # forward
            x_emb = emb[xb].reshape(B, d * E)           # (B, d*E)
            h1_pre = x_emb @ W1 + b1                    # (B, H1)
            h1 = np.maximum(h1_pre, 0, dtype=np.float32)
            h2_pre = h1 @ W2 + b2                       # (B, H2)
            h2 = np.maximum(h2_pre, 0, dtype=np.float32)
            logits = h2 @ W3 + b3                       # (B, C)

            # backward
            g = softmax_cross_entropy_grad(logits, yb)  # (B, C)
            grad_W3 = h2.T @ g
            grad_b3 = g.sum(axis=0)
            gh2 = g @ W3.T
            gh2[h2_pre <= 0] = 0.0
            grad_W2 = h1.T @ gh2
            grad_b2 = gh2.sum(axis=0)
            gh1 = gh2 @ W2.T
            gh1[h1_pre <= 0] = 0.0
            grad_W1 = x_emb.T @ gh1
            grad_b1 = gh1.sum(axis=0)
            # embedding gradient
            g_emb = (gh1 @ W1.T).reshape(B, d, E)
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, xb.reshape(-1), g_emb.reshape(-1, E))

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]
            # L2 regularization on weights (not biases/emb)
            grads[1] += L2 * W1
            grads[3] += L2 * W2
            grads[5] += L2 * W3

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x4D4C5032  # 'MLP2'
    header = struct.pack("<6i", magic, d, E, H1, H2, C)
    body = (emb.astype("<f4").tobytes() +
            W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes() +
            W3.astype("<f4").tobytes() + b3.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-mlp2 inference: ./infer weights.bin in.rec N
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

static inline void relu(float *x, int n) { for (int i = 0; i < n; i++) if (x[i] < 0) x[i] = 0; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x4D4C5032) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 24
        + (size_t)65 * E * 4
        + (size_t)d * E * H1 * 4 + (size_t)H1 * 4
        + (size_t)H1 * H2 * 4 + (size_t)H2 * 4
        + (size_t)H2 * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W1 = emb + 65 * E;
    const float *b1 = W1 + (size_t)d * E * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (size_t)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (size_t)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);
    float *x_emb = malloc(sizeof(float) * d * E);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding lookup and concatenate
        for (int j = 0; j < d; j++) {
            const float *e = emb + (size_t)xi[j] * E;
            memcpy(x_emb + j * E, e, E * sizeof(float));
        }

        // h1 = relu(x_emb @ W1 + b1)
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += x_emb[v] * W1[(size_t)v * H1 + u];
            h1[u] = sum;
        }
        relu(h1, H1);

        // h2 = relu(h1 @ W2 + b2)
        for (int u = 0; u < H2; u++) {
            float sum = b2[u];
            for (int v = 0; v < H1; v++) sum += h1[v] * W2[(size_t)v * H2 + u];
            h2[u] = sum;
        }
        relu(h2, H2);

        // logits = h2 @ W3 + b3
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int u = 0; u < H2; u++) sum += h2[u] * W3[(size_t)u * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```