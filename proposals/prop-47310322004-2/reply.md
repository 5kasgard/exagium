```hypothesis
We propose a factorization machine (FM) with shared embeddings (label-fm). FM captures pairwise feature interactions via low-rank embeddings, which is ideal for tabular data with mixed categorical/ordinal features. It should outperform label-linear by modeling interactions while staying faster than label-gbdt and label-mlp16 due to O(d*k) inference (d=14, k=8). If dev accuracy does not exceed 0.855, the added complexity is not justified over label-linear.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Exports: int32 magic 0x464D3132, d, k, C; float32 bias[C], W_lin[d][256][C], V[d][256][k]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
K = 8                 # embedding dimension
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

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
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters: bias[C], W_lin[d,256,C], V[d,256,K]
    bias = np.zeros(C, dtype=np.float32)
    W_lin = np.zeros((d, 256, C), dtype=np.float32)
    # Xavier initialization for embeddings
    scale = math.sqrt(6.0 / (256 + K))
    V = rng.uniform(-scale, scale, (d, 256, K)).astype(np.float32)

    params = [bias, W_lin, V]
    # Adam state: m, v for each param array
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)

            # ---- Forward ----
            # Linear part: for each class, sum over features of W_lin[feature, value, class]
            # We'll compute using advanced indexing
            # Shape (B, d, C) -> sum over d -> (B, C)
            lin = W_lin[np.arange(d), xb.T].transpose(1, 0, 2).sum(axis=1)  # (B, C)
            # Embedding part: V[feature, value] -> (B, d, K)
            emb = V[np.arange(d), xb.T].transpose(1, 0, 2)  # (B, d, K)
            # FM interaction: 0.5 * ( (sum_f emb)^2 - sum_f emb^2 )
            sum_emb = emb.sum(axis=1)           # (B, K)
            sum_emb_sq = (emb * emb).sum(axis=1) # (B, K)
            interaction = 0.5 * ((sum_emb * sum_emb) - sum_emb_sq).sum(axis=1, keepdims=True)  # (B, 1)
            # Scores
            scores = bias + lin + interaction   # (B, C)

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)  # (B, C)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = probs / B  # (B, C)

            # ---- Backward ----
            # Gradient for bias
            grad_bias = grad_scores.sum(axis=0)  # (C,)

            # Gradient for linear weights
            # grad_lin[feature, value, class] += sum over batch where xb[:,feature]==value of grad_scores[:,class]
            grad_W_lin = np.zeros_like(W_lin)
            for j in range(d):
                vals = xb[:, j]
                for c in range(C):
                    np.add.at(grad_W_lin[j, :, c], vals, grad_scores[:, c])

            # Gradient for embeddings V
            # dL/dV = dL/d_interaction * d_interaction/dV
            # dL/d_interaction = grad_scores.sum(axis=1)  (B,)
            grad_inter = grad_scores.sum(axis=1)  # (B,)
            # d_interaction/dV_{j,v,f} = x_{j,v} * (sum_emb_f - emb_{j,v,f})
            # So for each batch, feature j, value v, we add grad_inter * (sum_emb_f - emb_{j,v,f})
            grad_V = np.zeros_like(V)
            for j in range(d):
                vals = xb[:, j]
                emb_j = emb[:, j, :]  # (B, K)
                sum_emb_b = sum_emb   # (B, K)
                diff = sum_emb_b - emb_j  # (B, K)
                # For each sample, we add to grad_V[j, vals[b], :] += grad_inter[b] * diff[b]
                for b in range(B):
                    v = vals[b]
                    grad_V[j, v] += grad_inter[b] * diff[b]

            # Add L2 regularization gradients
            grad_W_lin += L2 * W_lin
            grad_V += L2 * V
            # bias not regularized

            grads = [grad_bias, grad_W_lin, grad_V]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    magic = 0x464D3132  # "FM12"
    out = struct.pack("<4i", magic, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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
    if (nw < 16 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * (C + (long)d * 256 * C + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *W_lin = bias + C;
    const float *V = W_lin + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * K);
    float *sum_emb_sq = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize scores with bias
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        // Zero accumulators
        for (int f = 0; f < K; f++) { sum_emb[f] = 0.0f; sum_emb_sq[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            // Linear part
            const float *w = W_lin + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
            // Embedding part
            const float *emb = V + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = emb[f];
                sum_emb[f] += val;
                sum_emb_sq[f] += val * val;
            }
        }
        // Interaction term
        float inter = 0.0f;
        for (int f = 0; f < K; f++) {
            inter += 0.5f * (sum_emb[f] * sum_emb[f] - sum_emb_sq[f]);
        }
        for (int c = 0; c < C; c++) scores[c] += inter;

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```