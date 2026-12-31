```hypothesis
Factorization Machine (FM) with rank-8 embeddings: captures pairwise feature interactions crucial for tabular data (e.g., education×occupation, marital×sex) while keeping inference at O(d·k) ≈ 112 ops/item. Linear term handles main effects; low-rank interactions add minimal parameters (~32K) and compute. If dev accuracy ≤ 0.8524 (label-linear) or Ir/item ≥ 1500, the hypothesis fails.
```
```python
"""Factorization Machine for tabular label tasks: linear + pairwise low-rank interactions.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights: magic 0x464D3100, d, k, C; float32 linear[d][256], V[d][256][k], bias[C]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, L2_V, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-5, 1e-5, 256, 600000, 100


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
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # One-hot encode each byte feature (256 values per feature)
    # Linear weights: (d, 256, C) but C=2 so (d, 256, 2)
    # FM embeddings: (d, 256, K)
    W = (rng.normal(0, 0.01, (d, 256, C))).astype(np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    bias = np.zeros(C, np.float32)

    n = X.shape[0]
    steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    # Adam state
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mV, vV = np.zeros_like(V), np.zeros_like(V)
    mb, vb = np.zeros_like(bias), np.zeros_like(bias)

    for _ in range(steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)

            # Gather weights for this batch
            # W_batch: (B, d, C), V_batch: (B, d, K)
            W_batch = W[np.arange(d), xb.T].transpose(1, 0, 2)   # (B, d, C)
            V_batch = V[np.arange(d), xb.T].transpose(1, 0, 2)   # (B, d, K)

            # Linear term: sum_j W[j, x_j, c] + bias[c]
            linear = W_batch.sum(axis=1) + bias   # (B, C)

            # FM interaction: 0.5 * sum_c ( (sum_j v_jc)^2 - sum_j v_jc^2 )
            sum_V = V_batch.sum(axis=1)           # (B, K)
            sum_V2 = (V_batch ** 2).sum(axis=1)   # (B, K)
            interaction = 0.5 * ((sum_V ** 2 - sum_V2).sum(axis=1, keepdims=True))  # (B, 1)
            # Broadcast to C classes
            logits = linear + interaction         # (B, C)

            # Softmax + cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B               # (B, C)

            # Gradients
            # dL/dW[j, v, c] = sum_{i: x_ij=v} grad_logits[i, c] + L2 * W
            # dL/dV[j, v, k] = sum_{i: x_ij=v} grad_logits[i, :].sum() * (sum_V[i,k] - V[i,j,k]) + L2_V * V
            # dL/dbias[c] = sum_i grad_logits[i, c]

            grad_W = np.zeros_like(W)
            grad_V = np.zeros_like(V)
            grad_bias = grad_logits.sum(axis=0)

            # Scatter-add gradients
            for j in range(d):
                vals = xb[:, j]
                for c in range(C):
                    np.add.at(grad_W[j, :, c], vals, grad_logits[:, c])
                # V gradient: for each k, sum_c grad_logits[:,c] * (sum_V[:,k] - V_batch[:,j,k])
                g_sum = grad_logits.sum(axis=1)   # (B,)
                for k in range(K):
                    factor = g_sum * (sum_V[:, k] - V_batch[:, j, k])
                    np.add.at(grad_V[j, :, k], vals, factor)

            grad_W += L2 * W
            grad_V += L2_V * V

            t += 1
            beta1, beta2 = 0.9, 0.999
            # Adam updates
            for param, grad, m, v in [(W, grad_W, mW, vW), (V, grad_V, mV, vV), (bias, grad_bias, mb, vb)]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Flatten linear: (d, 256, C) -> (d, 256, C) row-major
    # Flatten V: (d, 256, K)
    out = struct.pack("<4i", 0x464D3100, d, K, C)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class index (argmax).
 * Weights format: magic 0x464D3100, d, K, C; float32 W[d][256][C], V[d][256][K], bias[C].
 * Computes linear + 0.5 * ((sum V)^2 - sum V^2) per class. */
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
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *V = W + (long)d * 256 * C;
    const float *bias = V + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(sizeof(float) * K);
    float *sum_V2 = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear term
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *w = W + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }

        // FM interaction
        memset(sum_V, 0, sizeof(float) * K);
        memset(sum_V2, 0, sizeof(float) * K);
        for (int j = 0; j < d; j++) {
            const float *v = V + ((long)j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) {
                float val = v[kk];
                sum_V[kk] += val;
                sum_V2[kk] += val * val;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            float diff = sum_V[kk] * sum_V[kk] - sum_V2[kk];
            inter += diff;
        }
        inter *= 0.5f;
        for (int c = 0; c < C; c++) scores[c] += inter;

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```