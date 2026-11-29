```hypothesis
We propose a Factorization Machine family "label-fm" that adds pairwise feature interactions via a low-rank factor matrix (f=8). Adult's mixed ordinal/categorical features (e.g., education × occupation) benefit from explicit interactions. The model remains fast: inference adds only O(d·f) work per item. If dev accuracy ≤ label-linear (0.8524) or instructions/item exceed label-linear by >20%, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks: linear + pairwise interactions via factorized vectors.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Encodes ordinal as z-score, categorical as one-hot (unseen=0).
Learns bias, linear weights, and factor matrix V (k x f) with f=8 using Adam (lr=3e-3, L2=1e-4).
Exports per-byte lookup tables: magic 0x464D4C31, d, f, C; float32 bias, linear[d][256], factor_sum[d][256][f], factor_sqsum[d][256][f]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
F = 8  # factor size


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

    # Build encoders per column
    enc = []
    dims = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None]  # (256, 1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
        enc.append(E)
        dims.append(E.shape[1])

    # Expanded feature matrix Z (n x k)
    k = sum(dims)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n = Z.shape[0]

    # Initialize parameters
    w = (rng.uniform(-1, 1, k) * math.sqrt(6.0 / k)).astype(np.float32)
    V = (rng.uniform(-1, 1, (k, F)) * math.sqrt(6.0 / (k + F))).astype(np.float32)
    bias = np.float32(0.0)

    # Adam state
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    t = 0

    # Training loop
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]
            yy = y[idx]
            # Forward
            linear = z @ w + bias
            zV = z @ V  # (batch, F)
            interaction = 0.5 * np.sum(zV * zV - (z * z) @ (V * V), axis=1)
            logits = linear + interaction
            # Logistic loss gradient
            probs = 1.0 / (1.0 + np.exp(-logits))
            grad = (probs - yy).astype(np.float32)  # (batch,)
            # Gradients
            grad_w = z.T @ grad + L2 * w
            grad_b = grad.sum()
            # d(interaction)/dV = z.T @ (grad[:,None] * (zV - z * V))? Let's derive properly.
            # interaction_i = 0.5 * sum_f ( (sum_j z_ij V_jf)^2 - sum_j z_ij^2 V_jf^2 )
            # d/dV_af = sum_i grad_i * ( z_ia * (sum_j z_ij V_jf) - z_ia^2 * V_af )
            #         = sum_i grad_i * z_ia * (zV_if - z_ia * V_af)
            # So for each feature a, factor f: sum_i grad_i * z_ia * (zV_if - z_ia * V_af)
            # Vectorized: (grad[:,None] * z) @ (zV - z * V) ? Not exactly.
            # We'll compute per feature loop for clarity (k is small, ~ few hundred).
            grad_V = np.zeros_like(V)
            for a in range(k):
                za = z[:, a]
                if np.any(za != 0):
                    factor = grad * za  # (batch,)
                    # zV_if - z_ia * V_af
                    term = zV - za[:, None] * V[a]  # (batch, F)
                    grad_V[a] = factor @ term + L2 * V[a]

            # Adam update
            t += 1
            # w
            m_w = 0.9 * m_w + 0.1 * grad_w
            v_w = 0.999 * v_w + 0.001 * grad_w * grad_w
            w -= LR * (m_w / (1 - 0.9 ** t)) / (np.sqrt(v_w / (1 - 0.999 ** t)) + 1e-8)
            # bias
            m_b = 0.9 * m_b + 0.1 * grad_b
            v_b = 0.999 * v_b + 0.001 * grad_b * grad_b
            bias -= LR * (m_b / (1 - 0.9 ** t)) / (np.sqrt(v_b / (1 - 0.999 ** t)) + 1e-8)
            # V
            m_V = 0.9 * m_V + 0.1 * grad_V
            v_V = 0.999 * v_V + 0.001 * grad_V * grad_V
            V -= LR * (m_V / (1 - 0.9 ** t)) / (np.sqrt(v_V / (1 - 0.999 ** t)) + 1e-8)

    # Build lookup tables
    linear_tbl = np.zeros((d, 256), dtype=np.float32)
    factor_sum_tbl = np.zeros((d, 256, F), dtype=np.float32)
    factor_sqsum_tbl = np.zeros((d, 256, F), dtype=np.float32)
    off = 0
    for j in range(d):
        E = enc[j]
        dj = dims[j]
        w_seg = w[off:off + dj]
        V_seg = V[off:off + dj]
        linear_tbl[j] = E @ w_seg
        factor_sum_tbl[j] = E @ V_seg
        factor_sqsum_tbl[j] = (E * E) @ (V_seg * V_seg)
        off += dj

    # Write weights
    out = struct.pack("<4i", 0x464D4C31, d, F, C)
    out += np.array([bias], dtype=np.float32).tobytes()
    out += linear_tbl.astype("<f4").tobytes()
    out += factor_sum_tbl.astype("<f4").tobytes()
    out += factor_sqsum_tbl.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class (0/1).
 * Weights format: int32 magic(0x464D4C31), d, f, C; float32 bias; float32 linear[d][256];
 * float32 factor_sum[d][256][f]; float32 factor_sqsum[d][256][f]. */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], f = hd[2], C = hd[3];
    if (C != 2 || d != 14 || f != 8) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 * (1 + 2 * f);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + 1;
    const float *factor_sum = linear + (long)d * 256;
    const float *factor_sqsum = factor_sum + (long)d * 256 * f;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float score = *bias;
        float sumV[8] = {0};
        float sumV2[8] = {0};
        for (int j = 0; j < d; j++) {
            unsigned char b = xi[j];
            score += linear[(long)j * 256 + b];
            const float *fs = factor_sum + ((long)j * 256 + b) * f;
            const float *fs2 = factor_sqsum + ((long)j * 256 + b) * f;
            for (int k = 0; k < f; k++) {
                sumV[k] += fs[k];
                sumV2[k] += fs2[k];
            }
        }
        float interaction = 0.0f;
        for (int k = 0; k < f; k++) interaction += sumV[k] * sumV[k] - sumV2[k];
        score += 0.5f * interaction;
        unsigned char best = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```