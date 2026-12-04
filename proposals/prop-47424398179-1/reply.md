```hypothesis
Propose label-mlp-concat: a position-aware MLP on concatenated character embeddings.
Unlike label-linear which sums per-position embeddings (bag-of-words), this concatenates
16 embeddings (32-d each) into a 512-d vector, then applies two ReLU layers (256, 128)
before the 65-way output. This captures pairwise and higher-order interactions across
the 16-byte window, which is critical for character-level language modeling. With
~180k parameters trained by Adam (lr=1e-3, wd=1e-5, batch=64, 30 epochs) it should
exceed Kneser-Ney's 51.57% dev accuracy. If dev accuracy stays below 50%, the
architecture lacks the right inductive bias for this task.
```

```python
"""label-mlp-concat: MLP on concatenated character embeddings for next-char prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Architecture: 256x32 embed -> concat(16*32=512) -> ReLU(256) -> ReLU(128) -> Linear(65).
Adam lr=1e-3, weight_decay=1e-5, batch=64, epochs=30.
Weights format: magic 0x4D4C5043, int32 d,E,H1,H2,C; float32 emb[256*E], W1[512*H1], b1[H1],
W2[H1*H2], b2[H2], W3[H2*C], b3[C]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen on tuning split)
E = 32          # embedding dimension
H1 = 256        # first hidden layer
H2 = 128        # second hidden layer
SEED = 1
LR = 1e-3
WD = 1e-5
BATCH = 64
EPOCHS = 30

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def relu(x):
    return np.maximum(x, 0, dtype=np.float32)

def relu_grad(x):
    return (x > 0).astype(np.float32)

def softmax_cross_entropy_grad(logits, y):
    """logits: (B, C), y: (B,) -> gradient of loss w.r.t logits, shape (B, C)"""
    B = logits.shape[0]
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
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

    # Initialize parameters
    emb = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    W1 = rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H1)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H1), (H1, H2)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = rng.normal(0, math.sqrt(2.0 / H2), (H2, C)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2, W3, b3]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            x_emb = emb[xb]                 # (B, 16, E)
            x_flat = x_emb.reshape(B, -1)   # (B, 512)
            h1_pre = x_flat @ W1 + b1
            h1 = relu(h1_pre)
            h2_pre = h1 @ W2 + b2
            h2 = relu(h2_pre)
            logits = h2 @ W3 + b3           # (B, 65)

            # Loss gradient
            g_logits = softmax_cross_entropy_grad(logits, yb)  # (B, 65)

            # Backward
            g_W3 = h2.T @ g_logits + WD * W3
            g_b3 = g_logits.sum(axis=0)
            g_h2 = g_logits @ W3.T * relu_grad(h2_pre)
            g_W2 = h1.T @ g_h2 + WD * W2
            g_b2 = g_h2.sum(axis=0)
            g_h1 = g_h2 @ W2.T * relu_grad(h1_pre)
            g_W1 = x_flat.T @ g_h1 + WD * W1
            g_b1 = g_h1.sum(axis=0)
            # embedding gradient: scatter-add
            g_x_flat = g_h1 @ W1.T  # (B, 512)
            g_x_emb = g_x_flat.reshape(B, d, E)  # (B, 16, E)
            g_emb = np.zeros_like(emb)
            np.add.at(g_emb, xb, g_x_emb)
            g_emb += WD * emb

            grads = [g_emb, g_W1, g_b1, g_W2, g_b2, g_W3, g_b3]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    magic = 0x4D4C5043  # 'MLPC'
    header = struct.pack("<5i", magic, d, E, H1, H2, C)
    # Note: C is not in header? We'll put C in header as 6th int. Adjust: 6 ints.
    # Actually we need C for validation. Let's pack 6 ints.
    header = struct.pack("<6i", magic, d, E, H1, H2, C)
    body = (
        emb.astype("<f4").tobytes() +
        W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes() +
        W3.astype("<f4").tobytes() + b3.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-mlp-concat inference: ./infer weights.bin in.rec N
 * Each input record: 16 bytes. Output: 1 byte class index (0..64).
 * Weights format: magic 0x4D4C5043, int32 d,E,H1,H2,C;
 * float32 emb[256*E], W1[d*E*H1], b1[H1], W2[H1*H2], b2[H2], W3[H2*C], b3[C]. */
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

static inline float relu(float x) { return x > 0.0f ? x : 0.0f; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x4D4C5043) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (d != 16 || C != 65 || E <= 0 || H1 <= 0 || H2 <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 24L
        + 4L * 256 * E
        + 4L * (d * E) * H1 + 4L * H1
        + 4L * H1 * H2 + 4L * H2
        + 4L * H2 * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W1 = emb + 256 * E;
    const float *b1 = W1 + (long)d * E * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *buf_emb = malloc(sizeof(float) * d * E);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * E;
            memcpy(buf_emb + j * E, e, E * sizeof(float));
        }

        // h1 = relu(buf_emb @ W1 + b1)
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += buf_emb[v] * W1[(long)v * H1 + u];
            h1[u] = relu(sum);
        }

        // h2 = relu(h1 @ W2 + b2)
        for (int u = 0; u < H2; u++) {
            float sum = b2[u];
            for (int v = 0; v < H1; v++) sum += h1[v] * W2[(long)v * H2 + u];
            h2[u] = relu(sum);
        }

        // logits = h2 @ W3 + b3
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int u = 0; u < H2; u++) sum += h2[u] * W3[(long)u * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(buf_emb); free(h1); free(h2); free(logits);
    if (x) free(x);
    free(hd);
    return 0;
}
```