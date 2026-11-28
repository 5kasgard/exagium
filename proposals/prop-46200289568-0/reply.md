```hypothesis
Factorization Machine (FM) with rank-8 latent vectors on the expanded feature space. The Adult task has strong categorical interactions (e.g., education × occupation, marital-status × relationship) that a linear model misses. FM adds all pairwise interactions via low-rank dot products, costing only O(k·d_expanded) extra params and FLOPs. Target: >0.855 dev accuracy at ≤1200 Ir/item. If accuracy ≤0.853 or cost ≥2000 Ir/item, the family does not justify itself over label-linear.
```

```python
"""Factorization Machine (degree 2) for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: ordinal → z-scored (1 dim), categorical → one-hot over training values.
Model: y = w0 + Σ w_i x_i + Σ_{i<j} <v_i, v_j> x_i x_j  (v_i ∈ R^k, k=8).
Adam lr 3e-3, L2 1e-4 on linear, L2 1e-3 on factors, minibatch 64, epochs min(100, ceil(600000/n)).
Exported: magic 0x464D3231, d, k, C; float32 T[d][256][1+W], b1[W], W2[H][C], b2[C] (H=0 linear, H>0 MLP).
Here H=0 always; W = 1 + k (linear weight + k factors per expanded feature)."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2_LIN, L2_FM, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 1e-3, 64, 600000, 100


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
    rng = np.random.default_rng(SEED)

    # Build per-column encodings (same as label-linear)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])          # (256, 1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)                                              # (256, n_vals)

    # Expanded design matrix Z: (n, d_exp)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, d = Z.shape

    # Parameters: linear weights (d,) + factor matrix (d, K)
    W_lin = np.zeros(d, np.float32)
    V = (rng.normal(0, 0.01, (d, K))).astype(np.float32)

    # Adam state
    m_lin, v_lin = np.zeros_like(W_lin), np.zeros_like(W_lin)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)   # (batch, C)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            bsz = z.shape[0]

            # Linear term: z @ W_lin  (bsz,)
            lin = z @ W_lin

            # FM interaction: 0.5 * ( (z @ V)^2 - z^2 @ V^2 ) summed over k
            zV = z @ V                      # (bsz, K)
            z2 = z * z
            V2 = V * V
            inter = 0.5 * np.sum(zV * zV - z2 @ V2, axis=1)   # (bsz,)

            logits = (lin + inter)[:, None]   # (bsz, 1) for binary; but C=2
            # For multiclass we'd need per-class factors; here C=2, use single logit for class 1, class 0=0
            # Build (bsz, 2) logits
            logits2 = np.zeros((bsz, 2), np.float32)
            logits2[:, 1] = lin + inter
            g = softmax_grad(logits2, yy)     # (bsz, 2)

            # Gradients
            g1 = g[:, 1]                      # derivative w.r.t. logit_1
            # dL/dW_lin = z.T @ g1 + L2_lin * W_lin
            grad_lin = z.T @ g1 + L2_LIN * W_lin

            # dL/dV = z.T @ (g1[:,None] * zV) - (z2.T @ (g1[:,None] * V)) + L2_fm * V
            # More precisely: for each k, dL/dV_{ik} = g1 * (zV_{:,k} * z_i - z_i^2 * V_{ik})
            # Vectorized:
            grad_V = z.T @ (g1[:, None] * zV) - z2.T @ (g1[:, None] * V) + L2_FM * V

            t += 1
            # Adam update linear
            m_lin = 0.9 * m_lin + 0.1 * grad_lin
            v_lin = 0.999 * v_lin + 0.001 * grad_lin * grad_lin
            m_hat = m_lin / (1 - 0.9 ** t)
            v_hat = v_lin / (1 - 0.999 ** t)
            W_lin -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            # Adam update V
            m_V = 0.9 * m_V + 0.1 * grad_V
            v_V = 0.999 * v_V + 0.001 * grad_V * grad_V
            m_hat_V = m_V / (1 - 0.9 ** t)
            v_hat_V = v_V / (1 - 0.999 ** t)
            V -= LR * m_hat_V / (np.sqrt(v_hat_V) + 1e-8)

    # Export weights in a format compatible with infer.c
    # We'll export per-column lookup tables for linear + K factors.
    # For each original column j (0..13), for each byte value 0..255, we store (1 + K) floats:
    # [linear_weight, factor_1, ..., factor_K]
    # Layout: T[j][val][w] where w=0..K
    T = np.zeros((14, 256, 1 + K), np.float32)
    off = 0
    for j, E in enumerate(enc):
        nvals = E.shape[1]
        # Linear weights for this column's expanded features
        lin_slice = W_lin[off:off + nvals]          # (nvals,)
        V_slice = V[off:off + nvals]                # (nvals, K)
        # For each byte value, compute the linear combination through one-hot
        # E[val] is (nvals,) one-hot row
        T[j, :, 0] = E @ lin_slice                  # (256,)
        T[j, :, 1:] = E @ V_slice                   # (256, K)
        off += nvals

    magic = 0x464D3231  # "FM21"
    # Header: magic, d_orig=14, K, C
    out = struct.pack("<4i", magic, 14, K, C)
    # T: 14 * 256 * (1+K) floats
    out += T.astype("<f4").tobytes()
    # No hidden layer, no extra params
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (degree 2, rank K) for label tasks: ./infer weights.bin in.rec N
 * Input record: d_orig bytes (14). Output: 1 byte class index (0 or 1).
 * Weights format: magic(0x464D3231), d_orig, K, C; then T[d_orig][256][1+K] float32.
 * Score for class 1: Σ_j T[j][x_j][0] + 0.5 * Σ_k ( (Σ_j T[j][x_j][1+k])^2 - Σ_j T[j][x_j][1+k]^2 )
 * Class 0 score = 0. Argmax over {0,1}. */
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
    if (d != 14 || C != 2 || K < 1 || K > 32) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16 + 4L * d * 256 * (1 + K);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 4);   // [d][256][1+K]
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = 0.0f;
        float sum_v[32], sum_v2[32];   // K <= 32
        for (int kk = 0; kk < K; kk++) { sum_v[kk] = 0.0f; sum_v2[kk] = 0.0f; }

        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * (1 + K);
            linear += t[0];
            for (int kk = 0; kk < K; kk++) {
                float v = t[1 + kk];
                sum_v[kk] += v;
                sum_v2[kk] += v * v;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            inter += 0.5f * (sum_v[kk] * sum_v[kk] - sum_v2[kk]);
        }
        float score1 = linear + inter;   // class 1 logit; class 0 = 0
        unsigned char best = (score1 > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```