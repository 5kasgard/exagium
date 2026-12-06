```hypothesis
We propose a Factorization Machine (FM) family for tabular classification. FMs model pairwise feature interactions via low-rank embeddings, capturing non-linear relationships more effectively than linear models while remaining computationally lightweight. On the Adult dataset with 14 mixed-type features, the FM should outperform label-linear (0.8524) by learning feature crosses. If dev accuracy does not exceed label-linear or inference cost per item is not lower, the hypothesis fails.
```

```python
"""Factorization Machine family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: int32 magic 0x464D3231, d, k, C; float32 w0, W[d][256], V[d][256][k]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
K = 8          # embedding dimension
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 20    # fixed epochs; could be tuned but kept simple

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
    assert C == 2, "FM binary only"
    n = X.shape[0]

    # Convert labels to {-1, 1}
    y2 = (y * 2 - 1).astype(np.float32)

    rng = np.random.default_rng(SEED)
    # Parameters
    w0 = np.float32(0.0)
    W = np.zeros((d, 256), dtype=np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (b, d)
            yb = y2[idx]         # (b,)

            # Gather embeddings and linear weights for the batch
            # V_gather: (b, d, K)
            V_gather = V[np.arange(d), xb.T].transpose(1, 0, 2)   # (b, d, K)
            W_gather = W[np.arange(d), xb.T].T                    # (b, d)

            # Compute interaction term using FM trick: 0.5 * (sum_f S_f^2 - sum_j sum_f V_jf^2)
            S = V_gather.sum(axis=1)                 # (b, K)
            sum_sq = (V_gather ** 2).sum(axis=1)     # (b, K)
            interaction = 0.5 * ((S ** 2 - sum_sq).sum(axis=1))   # (b,)

            linear = W_gather.sum(axis=1)            # (b,)
            scores = w0 + linear + interaction       # (b,)

            # Logistic loss gradient wrt scores
            # L = log(1 + exp(-y * score))
            # dL/dscore = -y * sigmoid(-y * score) = -y / (1 + exp(y * score))
            z = yb * scores
            sig = 1.0 / (1.0 + np.exp(z))            # sigmoid(-z) = 1/(1+exp(z))
            grad_score = -yb * sig                   # (b,)

            # Gradients
            grad_w0 = grad_score.mean()
            # Linear weights: for each feature j, value v, gradient is mean of grad_score over samples where x_j==v
            grad_W = np.zeros_like(W)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(grad_W[j], vals, grad_score)
            grad_W /= len(idx)
            grad_W += L2 * W

            # Embedding gradients: for each feature j, value v, gradient is grad_score * sum_{i!=j} V[i, x_i]
            # Using the same trick: for each sample, the gradient for V[j, v] is grad_score * (S - V[j, v])
            grad_V = np.zeros_like(V)
            for j in range(d):
                vals = xb[:, j]
                Vj = V_gather[:, j, :]               # (b, K)
                # contribution for this feature: grad_score[:, None] * (S - Vj)
                contrib = grad_score[:, None] * (S - Vj)   # (b, K)
                for f in range(K):
                    np.add.at(grad_V[j, :, f], vals, contrib[:, f])
            grad_V /= len(idx)
            grad_V += L2 * V

            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * grad_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * grad_w0 * grad_w0
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + eps)

            # W
            m_W = beta1 * m_W + (1 - beta1) * grad_W
            v_W = beta2 * v_W + (1 - beta2) * grad_W * grad_W
            m_W_hat = m_W / (1 - beta1 ** t)
            v_W_hat = v_W / (1 - beta2 ** t)
            W -= LR * m_W_hat / (np.sqrt(v_W_hat) + eps)

            # V
            m_V = beta1 * m_V + (1 - beta1) * grad_V
            v_V = beta2 * v_V + (1 - beta2) * grad_V * grad_V
            m_V_hat = m_V / (1 - beta1 ** t)
            v_V_hat = v_V / (1 - beta2 ** t)
            V -= LR * m_V_hat / (np.sqrt(v_V_hat) + eps)

    # Write weights.bin
    magic = 0x464D3231  # "FM21" little-endian
    out = struct.pack("<4i", magic, d, K, C)
    out += struct.pack("<f", w0)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || K <= 0) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected_floats = 1L + (long)d * 256 + (long)d * 256 * K;
    if (nw != 16 + expected_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *W = p + 1;
    const float *V = W + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *S = malloc(sizeof(float) * K);
    float *sum_sq = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = 0.0f;
        for (int f = 0; f < K; f++) { S[f] = 0.0f; sum_sq[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            linear += W[(long)j * 256 + v];
            const float *Vjv = V + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = Vjv[f];
                S[f] += val;
                sum_sq[f] += val * val;
            }
        }

        float interaction = 0.0f;
        for (int f = 0; f < K; f++) {
            interaction += S[f] * S[f] - sum_sq[f];
        }
        interaction *= 0.5f;

        float score = w0 + linear + interaction;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```