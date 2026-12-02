```hypothesis
Family: label-embedmlp (per-position embeddings + two-layer MLP).
Why: Character prediction benefits from learned embeddings capturing byte similarity and positional context, which one-hot linear/MLP models lack. A 32-dim embedding per position (16*256*32 params) concatenated to 512-d, then MLP(512->256->65) adds capacity for nonlinear interactions while staying small.
Failure: If dev accuracy <= 0.515 (Kneser-Ney) or CPU cost > 5x label-linear, the family is not competitive.
```

```python
"""label-embedmlp: per-position byte embeddings + 2-layer ReLU MLP.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, last 20% of train.in)
E_DIM = 32          # embedding dimension per position
H1 = 256            # first hidden layer size
H2 = 65             # output classes (fixed by card)
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 128
EPOCHS = 30         # fixed epochs; tuning split used for early stopping if needed

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16 and C == 65

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Embeddings: [d, 256, E_DIM]
    emb = rng.normal(0, 0.01, size=(d, 256, E_DIM)).astype(np.float32)

    # MLP weights
    # Input: concatenated embeddings -> d * E_DIM
    in_dim = d * E_DIM
    W1 = rng.normal(0, math.sqrt(2.0 / in_dim), size=(in_dim, H1)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H1), size=(H1, H2)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # [B, d]
            yb = y[idx]          # [B]

            # Forward
            # Embedding lookup: [B, d, E_DIM]
            e = emb[:, xb.T].transpose(1, 0, 2)  # [B, d, E_DIM]
            flat = e.reshape(BATCH, -1)          # [B, d*E_DIM]
            h1 = flat @ W1 + b1
            h1_relu = np.maximum(h1, 0)
            logits = h1_relu @ W2 + b2

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)  # [B, C]

            # Backward
            # dlogits = probs
            # dW2 = h1_relu.T @ dlogits
            # db2 = dlogits.sum(0)
            # dh1_relu = dlogits @ W2.T
            # dh1 = dh1_relu * (h1 > 0)
            # dW1 = flat.T @ dh1
            # db1 = dh1.sum(0)
            # demb_flat = dh1 @ W1.T  -> [B, d*E_DIM] -> reshape [B, d, E_DIM]
            # demb: scatter-add to emb positions

            dW2 = h1_relu.T @ probs
            db2 = probs.sum(axis=0)
            dh1_relu = probs @ W2.T
            dh1 = dh1_relu * (h1 > 0)
            dW1 = flat.T @ dh1
            db1 = dh1.sum(axis=0)
            demb_flat = dh1 @ W1.T
            demb = demb_flat.reshape(BATCH, d, E_DIM)  # [B, d, E_DIM]

            # L2 regularization on weights (not embeddings)
            dW2 += L2 * W2
            dW1 += L2 * W1

            # Accumulate embedding gradients
            demb_sum = np.zeros_like(emb)
            for j in range(d):
                # xb[:, j] are byte indices for position j
                np.add.at(demb_sum[j], xb[:, j], demb[:, j])

            grads = [demb_sum, dW1, db1, dW2, db2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights: magic, d, E_DIM, H1, C
    # Embeddings: d * 256 * E_DIM floats
    # W1: in_dim * H1, b1: H1
    # W2: H1 * H2, b2: H2
    magic = 0x454D4245  # 'EMBE'
    header = struct.pack("<5i", magic, d, E_DIM, H1, C)
    out = header
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embedmlp inference: ./infer weights.bin in.rec N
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x454D4245) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t expected = 20 +
        (size_t)d * 256 * E * 4 +
        (size_t)d * E * H1 * 4 + H1 * 4 +
        (size_t)H1 * C * 4 + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (size_t)d * 256 * E;
    const float *b1 = W1 + (size_t)d * E * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (size_t)H1 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc((size_t)d * E * sizeof(float));
    float *h1 = malloc((size_t)H1 * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((size_t)j * 256 + xi[j]) * E;
            memcpy(concat + j * E, e, E * sizeof(float));
        }

        // Layer 1: concat @ W1 + b1 -> ReLU
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += concat[v] * W1[(size_t)v * H1 + u];
            h1[u] = sum > 0.0f ? sum : 0.0f;
        }

        // Layer 2: h1 @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H1; u++) sum += h1[u] * W2[(size_t)u * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(concat); free(h1); free(logits);
    return 0;
}
```