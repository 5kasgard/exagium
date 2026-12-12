```hypothesis
Factorization Machine (FM) with k=8 latent factors captures pairwise feature interactions (e.g., education×occupation, marital-status×relationship) crucial for tabular data, while maintaining near-linear inference cost via precomputed per-byte lookup tables. It should beat label-linear (0.8524) by modeling interactions label-linear misses, and beat label-mlp16 (0.8591) on cost since inference is just O(d·k) FLOPs with no hidden layer. Failure: dev accuracy ≤ 0.8524 or Ir/item ≥ 1000.
```
```python
"""Factorization Machine for tabular label tasks: pairwise interactions via k latent factors.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Encoding per card: ordinal z-scored (1 dim), categorical one-hot over training values.
FM: logit = w0 + Σ_j w_j[x_j] + 0.5 Σ_f ( (Σ_j V_j[x_j,f])^2 - Σ_j V_j[x_j,f]^2 ).
Exported as per-byte lookup tables: int32 magic 0x464D3130, d, k, C; float32 w0, w[d][256], V[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 200000, 50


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
    assert C == 2, "FM binary only"
    rng = np.random.default_rng(SEED)

    # Build per-feature encodings and track column ranges
    encodings = []
    col_ranges = []  # (start, end) in concatenated one-hot space
    col = 0
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j]
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            # Single column: z-scored value
            E = ((np.arange(256) - mu) / sd).astype(np.float32)[:, None]  # (256, 1)
            encodings.append(E)
            col_ranges.append((col, col + 1))
            col += 1
        else:
            vals = np.unique(v)
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            encodings.append(E)
            col_ranges.append((col, col + len(vals)))
            col += len(vals)

    # Concatenated one-hot design matrix Z (n, D)
    D = col
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(encodings)], axis=1).astype(np.float32)
    n = Z.shape[0]

    # FM parameters
    w0 = np.float32(0.0)
    w = rng.normal(0, 0.01, D).astype(np.float32)
    V = rng.normal(0, 0.01, (D, K)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            bsz = len(yy)

            # FM forward
            # Linear term
            linear = z @ w  # (bsz,)
            # Interaction term
            zV = z @ V  # (bsz, K)
            inter = 0.5 * np.sum(zV * zV - (z * z) @ (V * V), axis=1)  # (bsz,)
            logit = w0 + linear + inter

            # Logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logit))
            grad = (p - yy).astype(np.float32)  # (bsz,)

            # Gradients
            gw0 = grad.mean()
            gw = (z.T @ grad) / bsz + L2 * w
            # d(inter)/dV = z.T @ (grad[:,None] * (zV - z[:,:,None] * V[None,:,:]))
            # Vectorized: for each feature j, grad_V[j] = sum_i grad_i * (zV_i - z_ij * V_j)
            gV = np.zeros_like(V)
            for j in range(D):
                zj = z[:, j:j+1]  # (bsz, 1)
                gV[j] = (grad[:, None] * (zV - zj * V[j])).sum(axis=0) / bsz + L2 * V[j]

            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (math.sqrt(v_w0 / (1 - beta2 ** t)) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)
            # V
            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * gV * gV
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    # Export per-byte lookup tables
    # w_table[j][v] = w[col] for the column corresponding to feature j, value v
    # V_table[j][v][f] = V[col, f]
    w_table = np.zeros((X.shape[1], 256), dtype=np.float32)
    V_table = np.zeros((X.shape[1], 256, K), dtype=np.float32)

    for j, (start, end) in enumerate(col_ranges):
        E = encodings[j]  # (256, num_cols)
        # w_table[j] = E @ w[start:end]  -> (256,)
        w_table[j] = E @ w[start:end]
        # V_table[j] = E @ V[start:end]  -> (256, K)
        V_table[j] = E @ V[start:end]

    # Pack: magic, d, k, C, w0, w_table, V_table
    out = struct.pack("<4i", 0x464D3130, X.shape[1], K, C)
    out += struct.pack("<f", w0)
    out += w_table.astype("<f4").tobytes()
    out += V_table.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class (0 or 1).
 * Format: int32 magic 0x464D3130, d, k, C; float32 w0, w[d][256], V[d][256][k]. */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || K > 64 || d < 1 || d > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }

    const float *ptr = (const float *)(hd + 4);
    float w0 = *ptr++;
    const float *w_table = ptr; ptr += (long)d * 256;
    const float *V_table = ptr; ptr += (long)d * 256 * K;
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(sizeof(float) * K);
    float *sum_V2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = w0;
        for (int f = 0; f < K; f++) { sum_V[f] = 0.0f; sum_V2[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            linear += w_table[(long)j * 256 + v];
            const float *Vj = V_table + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = Vj[f];
                sum_V[f] += val;
                sum_V2[f] += val * val;
            }
        }

        float inter = 0.0f;
        for (int f = 0; f < K; f++) {
            float s = sum_V[f];
            inter += 0.5f * (s * s - sum_V2[f]);
        }
        float logit = linear + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```