```hypothesis
Family: label-embsum (position-specific embedding sum + linear). Why: character-level language modeling benefits from distributed representations; summing 16 position-specific embeddings (size D=64) captures pairwise interactions while keeping inference at O(d*D + D*C) ≈ 13k FLOPs, cheaper than label-linear's 266k. Failure: dev accuracy ≤ 0.3375 (label-linear) or CPU cost per item > 1.2× label-linear.
```

```python
"""Embedding-sum-linear family for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
D = 64            # embedding dimension
SEED = 1
LR = 0.01
BATCH = 64
EPOCHS = 20
L2 = 1e-5
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

MAGIC = 0x454D4244  # 'EMBD' little-endian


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Embeddings: (d, 256, D) float32
    scale = 1.0 / math.sqrt(D)
    emb = (rng.normal(0, scale, (d, 256, D))).astype(np.float32)
    W = (rng.normal(0, scale, (D, C))).astype(np.float32)
    b = np.zeros(C, np.float32)

    # Adam state
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward: sum embeddings per position
            # emb_sum = sum_j emb[j, xb[:, j]]  -> (B, D)
            emb_sum = np.zeros((B, D), np.float32)
            for j in range(d):
                emb_sum += emb[j, xb[:, j]]

            logits = emb_sum @ W + b            # (B, C)
            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B             # (B, C)

            # Gradients
            grad_W = emb_sum.T @ grad_logits + L2 * W   # (D, C)
            grad_b = grad_logits.sum(axis=0)            # (C,)
            grad_emb_sum = grad_logits @ W.T            # (B, D)

            # Backprop to embeddings
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                # For each position, scatter-add grad_emb_sum to corresponding embedding rows
                np.add.at(grad_emb[j], xb[:, j], grad_emb_sum)
            grad_emb += L2 * emb

            # Adam update
            t += 1
            # embeddings
            m_emb = BETA1 * m_emb + (1 - BETA1) * grad_emb
            v_emb = BETA2 * v_emb + (1 - BETA2) * (grad_emb * grad_emb)
            m_emb_hat = m_emb / (1 - BETA1 ** t)
            v_emb_hat = v_emb / (1 - BETA2 ** t)
            emb -= LR * m_emb_hat / (np.sqrt(v_emb_hat) + EPS)
            # W
            m_W = BETA1 * m_W + (1 - BETA1) * grad_W
            v_W = BETA2 * v_W + (1 - BETA2) * (grad_W * grad_W)
            m_W_hat = m_W / (1 - BETA1 ** t)
            v_W_hat = v_W / (1 - BETA2 ** t)
            W -= LR * m_W_hat / (np.sqrt(v_W_hat) + EPS)
            # b
            m_b = BETA1 * m_b + (1 - BETA1) * grad_b
            v_b = BETA2 * v_b + (1 - BETA2) * (grad_b * grad_b)
            m_b_hat = m_b / (1 - BETA1 ** t)
            v_b_hat = v_b / (1 - BETA2 ** t)
            b -= LR * m_b_hat / (np.sqrt(v_b_hat) + EPS)

    # Write weights.bin
    # Header: magic, d, D, C (4 int32)
    header = struct.pack("<4i", MAGIC, d, D, C)
    # Embeddings: d * 256 * D floats (row-major: position, byte, dim)
    emb_bytes = emb.astype("<f4").tobytes()
    # W: D * C floats (row-major)
    W_bytes = W.astype("<f4").tobytes()
    # b: C floats
    b_bytes = b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + emb_bytes + W_bytes + b_bytes)


if __name__ == "__main__":
    main()
```

```c
/* Embedding-sum-linear inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index). */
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
    if (nw < 16 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *W = emb + (long)d * 256 * D;
    const float *b = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = (float *)malloc(sizeof(float) * D);
    float *scores = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(acc, 0, D * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * D;
            for (int u = 0; u < D; u++) acc[u] += e[u];
        }

        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int u = 0; u < D; u++) {
            float a = acc[u];
            if (a != 0.0f) {
                const float *w = W + (long)u * C;
                for (int c = 0; c < C; c++) scores[c] += a * w[c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```