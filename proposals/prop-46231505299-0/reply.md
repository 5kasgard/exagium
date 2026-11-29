```hypothesis
Family: label-fm (Factorization Machine). 
Why: Adult has known feature interactions (e.g., education × occupation) that linear models miss; FM adds pairwise interactions via low-rank embeddings (k=8) with only ~32k extra parameters, keeping inference fast (O(d·k)). 
Failure signal: dev accuracy ≤ label-linear (0.8524) or instructions/item ≥ 2× label-linear.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Embeds each feature value (0-255) into k-dim vectors,
adds linear weights per value, global bias. Trained with Adam (lr=0.01, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))).
Exports: magic 0x464D4C31, int32 d,k,C; float32 E[d][256][k], W[d][256], bias."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K = 8          # embedding dimension (chosen on tuning split)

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
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters: embeddings E[d, 256, K], linear weights W[d, 256], bias
    E = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    W = np.zeros((d, 256), dtype=np.float32)
    bias = np.float32(0.0)

    # Adam state
    mE, vE = np.zeros_like(E), np.zeros_like(E)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.float32(0.0), np.float32(0.0)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d) uint8
            yb = y[idx]          # (b,) int64
            b = xb.shape[0]

            # Forward
            linear = bias + np.sum(W[np.arange(d), xb.T], axis=0)   # (b,)
            # Embeddings: gather E[j, xb[:, j], :] -> (b, d, K)
            emb = E[np.arange(d), xb.T]  # (d, b, K) -> transpose to (b, d, K)
            emb = emb.transpose(1, 0, 2)
            sum_E = emb.sum(axis=1)      # (b, K)
            sum_E_sq = (emb * emb).sum(axis=1)
            interaction = 0.5 * np.sum(sum_E * sum_E - sum_E_sq, axis=1)
            logit = linear + interaction

            # Loss gradient
            p = 1.0 / (1.0 + np.exp(-logit))
            grad_logit = (p - yb).astype(np.float32) / b   # (b,)

            # Gradients
            # linear part: d_linear/d_W = 1 per feature
            grad_W = np.zeros_like(W)
            for j in range(d):
                np.add.at(grad_W[j], xb[:, j], grad_logit)
            grad_bias = grad_logit.sum()

            # interaction part: d_interaction/d_E_j = (sum_E - E_j) * grad_logit
            grad_E = np.zeros_like(E)
            for j in range(d):
                ej = emb[:, j, :]                 # (b, K)
                diff = sum_E - ej                 # (b, K)
                g = grad_logit[:, None] * diff    # (b, K)
                np.add.at(grad_E[j], xb[:, j], g)

            # L2 regularization
            grad_W += L2 * W
            grad_E += L2 * E
            grad_bias += L2 * bias

            # Adam update
            t += 1
            # W
            mW = beta1 * mW + (1 - beta1) * grad_W
            vW = beta2 * vW + (1 - beta2) * (grad_W * grad_W)
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + eps)

            # E
            mE = beta1 * mE + (1 - beta1) * grad_E
            vE = beta2 * vE + (1 - beta2) * (grad_E * grad_E)
            mE_hat = mE / (1 - beta1 ** t)
            vE_hat = vE / (1 - beta2 ** t)
            E -= LR * mE_hat / (np.sqrt(vE_hat) + eps)

            # bias
            mb = beta1 * mb + (1 - beta1) * grad_bias
            vb = beta2 * vb + (1 - beta2) * (grad_bias * grad_bias)
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            bias -= LR * mb_hat / (np.sqrt(vb_hat) + eps)

    # Export weights
    # magic, d, K, C
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += E.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += np.array([bias], dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (feature indices 0-255). Output: one byte class (0/1). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || K > 64 || d < 1 || d > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * K + (long)d * 256 + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *E = (const float *)(hd + 4);
    const float *W = E + (long)d * 256 * K;
    const float *bias = W + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_E[64], sum_E_sq[64];   // K <= 64

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = bias[0];
        for (int f = 0; f < K; f++) { sum_E[f] = 0.0f; sum_E_sq[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            int idx = xi[j];
            linear += W[(long)j * 256 + idx];
            const float *ej = E + ((long)j * 256 + idx) * K;
            for (int f = 0; f < K; f++) {
                float v = ej[f];
                sum_E[f] += v;
                sum_E_sq[f] += v * v;
            }
        }

        float interaction = 0.0f;
        for (int f = 0; f < K; f++) {
            float s = sum_E[f];
            interaction += s * s - sum_E_sq[f];
        }
        interaction *= 0.5f;
        float score = linear + interaction;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```