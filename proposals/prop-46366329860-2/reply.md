```hypothesis
We propose "label-emb", an embedding-based logistic regression. Each of the 16 context positions has a learned embedding vector (dimension D=32) for each of the 256 byte values. The 16 embeddings are summed and fed to a linear classifier (65 classes). This low-rank factorization of the full one-hot weight matrix reduces parameters (≈133k vs 266k) while capturing similarities between byte values (e.g., letters, punctuation), which should improve generalization on this character-level language task. If dev accuracy does not exceed label-linear's 0.3375, or if inference cost per item increases significantly, the model does not meet its goal.
```

```python
"""label-emb: embedding-based logistic regression for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
D = 32                  # embedding dimension
SEED = 1
LR = 0.03
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000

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

    # Initialize parameters
    # embeddings: list of 16 arrays, each (256, D)
    embeddings = [(rng.normal(0, 1/math.sqrt(D), (256, D))).astype(np.float32) for _ in range(d)]
    W = (rng.normal(0, 1/math.sqrt(D), (D, C))).astype(np.float32)
    b = np.zeros(C, np.float32)

    params = embeddings + [W, b]
    # Adam state
    m = [np.zeros_like(p, np.float32) for p in params]
    v = [np.zeros_like(p, np.float32) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = len(yb)

            # Forward: sum embeddings
            summed = np.zeros((B, D), np.float32)
            for p in range(d):
                summed += embeddings[p][xb[:, p]]   # (B, D)

            logits = summed @ W + b                 # (B, C)
            # Stable softmax
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # Loss gradient (cross-entropy)
            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B                        # (B, C)

            # Gradients
            grad_W = summed.T @ grad_logits + L2 * W        # (D, C)
            grad_b = grad_logits.sum(axis=0)                # (C,)
            grad_summed = grad_logits @ W.T                 # (B, D)

            grad_embeddings = []
            for p in range(d):
                # scatter-add: for each sample, add grad_summed[i] to embedding[xb[i, p]]
                g = np.zeros((256, D), np.float32)
                np.add.at(g, xb[:, p], grad_summed)
                g += L2 * embeddings[p]
                grad_embeddings.append(g)

            grads = grad_embeddings + [grad_W, grad_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Magic: 0x454D424C ('EMBL' little-endian)
    magic = 0x454D424C
    header = struct.pack("<4i", magic, d, D, C)
    # Embeddings: 16 * 256 * D floats
    emb_bytes = b"".join(e.astype("<f4").tobytes() for e in embeddings)
    W_bytes = W.astype("<f4").tobytes()
    b_bytes = b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + emb_bytes + W_bytes + b_bytes)

if __name__ == "__main__":
    main()
```

```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 16 || C != 65 || D <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected_floats = 16L * 256 * D + (long)D * C + C;
    if (nw != 16 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *W = emb + 16L * 256 * D;
    const float *b = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *summed = malloc(sizeof(float) * D);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < D; j++) summed[j] = 0.0f;
        for (int p = 0; p < d; p++) {
            const float *e = emb + ((long)p * 256 + xi[p]) * D;
            for (int j = 0; j < D; j++) summed[j] += e[j];
        }

        for (int c = 0; c < C; c++) logits[c] = b[c];
        for (int j = 0; j < D; j++) {
            float sj = summed[j];
            const float *w = W + (long)j * C;
            for (int c = 0; c < C; c++) logits[c] += sj * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```