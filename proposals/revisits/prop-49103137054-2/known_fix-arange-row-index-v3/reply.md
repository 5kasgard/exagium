```hypothesis
A neural factorization machine (NFM) with a 16-dimensional latent space captures pairwise feature interactions on the quantized Adult features. It treats all 14 input bytes as categorical (256 values each), learns a latent vector per (feature, value) pair, and computes the FM interaction term via the efficient sum-squared trick, followed by a tiny linear head. This should exceed label-linear accuracy (0.8524) because the Adult task benefits from feature crosses (e.g., education × occupation), while inference stays fast: 14 table lookups, a few vector ops, and a 16×2 matvec per record. Failure: dev accuracy ≤ 0.8524 or inference cost > 2× label-linear.
```
```python
"""Neural Factorization Machine for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Exports: magic 0x464D4E31, d, k, C; float32 V[d][256][k], L[d][256][C], W[k][C], b[C]."""
import json, math, struct, sys

import numpy as np

K = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    # training data: list of bytes objects, each length d
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    n = len(X_bytes)
    # convert to numpy array of uint8 (n, d)
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(n, d)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)

    rng = np.random.default_rng(SEED)

    # parameters
    # V: (d, 256, K) latent vectors
    V = (rng.standard_normal((d, 256, K), dtype=np.float32) * math.sqrt(2.0 / K)).astype(np.float32)
    # L: (d, 256, C) linear weights per feature value
    L = np.zeros((d, 256, C), dtype=np.float32)
    # W: (K, C) output weights
    W = (rng.standard_normal((K, C), dtype=np.float32) * math.sqrt(2.0 / K)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    params = [V, L, W, b]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d) uint8
            yb = y[idx]          # (B,) int64
            B = len(idx)

            # gather embeddings
            # V_gather: (B, d, K)
            V_gather = V[np.arange(d), xb.T].transpose(1, 0, 2)   # fancy indexing: V[j, xb[:,j], :]
            # L_gather: (B, d, C)
            L_gather = L[np.arange(d), xb.T].transpose(1, 0, 2)

            # sum over features
            sum_V = V_gather.sum(axis=1)                 # (B, K)
            sum_V2 = (V_gather * V_gather).sum(axis=1)   # (B, K)
            interaction = 0.5 * (sum_V * sum_V - sum_V2)  # (B, K)

            linear = L_gather.sum(axis=1)                # (B, C)

            scores = linear + interaction @ W + b        # (B, C)

            # softmax + cross-entropy gradient
            max_s = scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = probs / B                      # (B, C)

            # gradients
            grad_W = interaction.T @ grad_scores + L2 * W          # (K, C)
            grad_b = grad_scores.sum(axis=0) + L2 * b              # (C,)
            grad_interaction = grad_scores @ W.T                   # (B, K)
            grad_linear = grad_scores                              # (B, C)

            # back to V_gather and L_gather
            # interaction = 0.5*(sum_V^2 - sum_V2)
            # d interaction / d sum_V = sum_V
            # d interaction / d sum_V2 = -0.5
            # sum_V = sum_j V_gather[:,j,:]  -> grad_V_gather += grad_interaction * sum_V[:,None,:] (broadcast)
            # sum_V2 = sum_j V_gather[:,j,:]^2 -> grad_V_gather += grad_interaction * (-0.5) * 2 * V_gather = -grad_interaction * V_gather
            # combined: grad_V_gather = grad_interaction[:,None,:] * (sum_V[:,None,:] - V_gather)
            grad_V_gather = grad_interaction[:, None, :] * (sum_V[:, None, :] - V_gather)   # (B, d, K)
            grad_V_gather += L2 * V_gather

            # grad_L_gather = grad_linear[:,None,:]  (broadcast over d)
            grad_L_gather = grad_linear[:, None, :] + L2 * L_gather   # (B, d, C)

            # scatter-add to parameter gradients
            grad_V = np.zeros_like(V)
            grad_L = np.zeros_like(L)
            # we have indices xb (B, d)
            # For each feature j, we add grad_V_gather[:,j,:] to grad_V[j, xb[:,j], :]
            # Use np.add.at for deterministic accumulation
            for j in range(d):
                np.add.at(grad_V[j], xb[:, j], grad_V_gather[:, j, :])
                np.add.at(grad_L[j], xb[:, j], grad_L_gather[:, j, :])

            grads = [grad_V, grad_L, grad_W, grad_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic, d, K, C
    out = struct.pack("<4i", 0x464D4E31, d, K, C)
    out += V.astype("<f4").tobytes()
    out += L.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Neural Factorization Machine inference for tabular byte features.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (d=14). Output: 1 byte class index. */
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
    if (nw < 16 || hd[0] != 0x464D4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad header dims\n"); return 3; }
    size_t expected = 16
        + (size_t)d * 256 * K * sizeof(float)   /* V */
        + (size_t)d * 256 * C * sizeof(float)   /* L */
        + (size_t)K * C * sizeof(float)         /* W */
        + (size_t)C * sizeof(float);            /* b */
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *V = p; p += (size_t)d * 256 * K;
    const float *L = p; p += (size_t)d * 256 * C;
    const float *W = p; p += (size_t)K * C;
    const float *b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *sum_V = calloc(K, sizeof(float));
    float *sum_V2 = calloc(K, sizeof(float));
    float *interaction = calloc(K, sizeof(float));
    float *scores = calloc(C, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(sum_V, 0, K * sizeof(float));
        memset(sum_V2, 0, K * sizeof(float));
        memset(scores, 0, C * sizeof(float));

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *Vjv = V + ((size_t)j * 256 + v) * K;
            const float *Ljv = L + ((size_t)j * 256 + v) * C;
            for (int kk = 0; kk < K; kk++) {
                float val = Vjv[kk];
                sum_V[kk] += val;
                sum_V2[kk] += val * val;
            }
            for (int c = 0; c < C; c++) scores[c] += Ljv[c];
        }

        for (int kk = 0; kk < K; kk++)
            interaction[kk] = 0.5f * (sum_V[kk] * sum_V[kk] - sum_V2[kk]);

        for (int c = 0; c < C; c++) {
            float acc = b[c];
            for (int kk = 0; kk < K; kk++) acc += interaction[kk] * W[(size_t)kk * C + c];
            scores[c] = acc;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(sum_V); free(sum_V2); free(interaction); free(scores);
    return 0;
}
```