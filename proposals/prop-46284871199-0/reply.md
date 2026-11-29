```hypothesis
We propose a Factorization Machine (FM) with a small latent dimension (k=8) to capture pairwise feature interactions. The adult dataset mixes categorical and ordinal features; FM learns per-value embeddings and models interactions via dot products, often boosting accuracy over linear models while keeping inference cost low (O(d·k)). If dev accuracy does not exceed label-linear (0.8524) or inference cost exceeds label-linear significantly, the approach fails.
```

```python
"""Factorization Machine for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x464D3130, int32 d, C, k; float32 global_bias;
float32 biases[d][256]; float32 embeddings[d][256][k]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen a priori; could be tuned on last 20% of train.in)
K = 8
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 256
EPOCHS = 10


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
    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0 or 1
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters (float32)
    global_bias = np.float32(0.0)
    biases = np.zeros((d, 256), dtype=np.float32)
    embeddings = rng.normal(0, 0.01, size=(d, 256, K)).astype(np.float32)

    # Adam state
    m_gb, v_gb = np.float32(0.0), np.float32(0.0)
    m_b = np.zeros_like(biases)
    v_b = np.zeros_like(biases)
    m_e = np.zeros_like(embeddings)
    v_e = np.zeros_like(embeddings)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for start in range(0, n, BATCH):
            idx = order[start:start + BATCH]
            Xb = X[idx]
            yb = y[idx]
            B = Xb.shape[0]

            # Forward pass
            sum_bias = np.zeros(B, dtype=np.float32)
            sum_emb = np.zeros((B, K), dtype=np.float32)
            sum_emb_sq = np.zeros((B, K), dtype=np.float32)

            for j in range(d):
                vals = Xb[:, j]
                sum_bias += biases[j, vals]
                emb = embeddings[j, vals]          # (B, K)
                sum_emb += emb
                sum_emb_sq += emb * emb

            interaction = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1)
            scores = global_bias + sum_bias + interaction

            # Logistic loss gradients
            sig = 1.0 / (1.0 + np.exp(-scores))
            grad_score = (sig - yb).astype(np.float32)  # (B,)

            # Gradients for global bias
            g_gb = np.sum(grad_score)

            # Gradients for biases and embeddings
            g_b = np.zeros_like(biases)
            g_e = np.zeros_like(embeddings)

            for j in range(d):
                vals = Xb[:, j]
                # bias gradient
                np.add.at(g_b[j], vals, grad_score)
                # embedding gradient: grad_score * (sum_emb - emb)
                # sum_emb is (B,K), emb is (B,K)
                diff = sum_emb - embeddings[j, vals]   # (B,K)
                for u in range(K):
                    np.add.at(g_e[j, :, u], vals, grad_score * diff[:, u])

            # Add L2 regularization
            g_b += L2 * biases
            g_e += L2 * embeddings

            # Adam update
            t += 1
            # global bias
            m_gb = beta1 * m_gb + (1 - beta1) * g_gb
            v_gb = beta2 * v_gb + (1 - beta2) * g_gb * g_gb
            m_gb_hat = m_gb / (1 - beta1 ** t)
            v_gb_hat = v_gb / (1 - beta2 ** t)
            global_bias -= LR * m_gb_hat / (np.sqrt(v_gb_hat) + eps)

            # biases
            m_b = beta1 * m_b + (1 - beta1) * g_b
            v_b = beta2 * v_b + (1 - beta2) * g_b * g_b
            m_b_hat = m_b / (1 - beta1 ** t)
            v_b_hat = v_b / (1 - beta2 ** t)
            biases -= LR * m_b_hat / (np.sqrt(v_b_hat) + eps)

            # embeddings
            m_e = beta1 * m_e + (1 - beta1) * g_e
            v_e = beta2 * v_e + (1 - beta2) * g_e * g_e
            m_e_hat = m_e / (1 - beta1 ** t)
            v_e_hat = v_e / (1 - beta2 ** t)
            embeddings -= LR * m_e_hat / (np.sqrt(v_e_hat) + eps)

    # Write weights.bin
    # magic, d, C, k
    header = struct.pack("<4i", 0x464D3130, d, C, K)
    # global_bias
    body = struct.pack("<f", global_bias)
    # biases (d*256 floats)
    body += biases.astype("<f4").tobytes()
    # embeddings (d*256*K floats)
    body += embeddings.astype("<f4").tobytes()

    with open(sys.argv[4], "wb") as f:
        f.write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class index (0 or 1).
 * Weights format: magic 0x464D3130, int32 d, C, k; float global_bias;
 * float biases[d][256]; float embeddings[d][256][k]. */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    if (C != 2 || d != 14 || K <= 0) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    float global_bias = *ptr++;
    const float (*biases)[256] = (const float (*)[256])ptr;
    ptr += d * 256;
    const float (*embeddings)[256][K] = (const float (*)[256][K])ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_emb[K];
    float sum_emb_sq[K];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = global_bias;
        for (int u = 0; u < K; u++) { sum_emb[u] = 0.0f; sum_emb_sq[u] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            score += biases[j][val];
            for (int u = 0; u < K; u++) {
                float e = embeddings[j][val][u];
                sum_emb[u] += e;
                sum_emb_sq[u] += e * e;
            }
        }
        float interaction = 0.0f;
        for (int u = 0; u < K; u++) {
            interaction += sum_emb[u] * sum_emb[u] - sum_emb_sq[u];
        }
        score += 0.5f * interaction;

        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```