```hypothesis
We propose label-fm, a factorization machine with per-class latent vectors (k=8). It uses the same per-feature encoding as label-linear (z-scored ordinal, one-hot categorical) but adds a low-rank pairwise interaction term. This captures feature interactions crucial for tabular data while keeping inference fast: O(d*k*C) ≈ 14*8*2=224 multiply-adds per item, only ~1.3x label-linear's cost. If dev accuracy does not exceed 0.8524, the interactions are not beneficial for this task.
```

```python
"""Factorization Machine for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: ordinal -> z-scored single column, categorical -> one-hot over training values.
Model: score_c = bias_c + sum_j L_j[x_j, c] + 0.5 * sum_f ( (sum_j V_j[x_j, f, c])^2 - sum_j V_j[x_j, f, c]^2 )
Trained with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))). Deterministic seed=1.
Exports per-byte lookup tables: magic 0x464D3130, d, k, C; float32 L[d][256][C], V[d][256][k][C], bias[C]."""
import json, math, struct, sys

import numpy as np

K = 8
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    types = card["input"]["types"]

    # Build encoding matrices per feature (same as label-linear)
    enc = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])          # (256, 1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)                                              # (256, n_cat)

    # Concatenated encoding dimension Ktot
    Ktot = sum(E.shape[1] for E in enc)
    offsets = np.cumsum([0] + [E.shape[1] for E in enc])

    # Build Z matrix (n, Ktot)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n = Z.shape[0]

    # Parameters: linear W_lin (Ktot, C), latent V (Ktot, K, C), bias (C)
    rng = np.random.default_rng(SEED)
    W_lin = np.zeros((Ktot, C), dtype=np.float32)
    V = (rng.uniform(-1, 1, (Ktot, K, C)) * math.sqrt(6.0 / Ktot)).astype(np.float32)
    bias = np.zeros(C, dtype=np.float32)
    params = [W_lin, V, bias]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_cross_entropy_grad(scores, yy):
        # scores (B, C), yy (B,)
        S = scores - scores.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)   # (B, C)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            B = len(yy)

            # Forward
            lin = z @ W_lin + bias                         # (B, C)
            # Interaction: for each class c, compute 0.5 * sum_f ( (z @ V[:,f,c])^2 - (z^2) @ (V[:,f,c]^2) )
            zV = np.einsum('bi,ikc->bkc', z, V)            # (B, K, C)
            z2 = z ** 2
            V2 = V ** 2
            zV2 = np.einsum('bi,ikc->bkc', z2, V2)         # (B, K, C)
            inter = 0.5 * np.sum(zV * zV - zV2, axis=1)    # (B, C)
            scores = lin + inter

            # Loss gradient
            g = softmax_cross_entropy_grad(scores, yy)     # (B, C)

            # Gradients
            grad_W_lin = z.T @ g + L2 * W_lin              # (Ktot, C)
            grad_bias = g.sum(axis=0)                      # (C,)

            # Gradient for V: dL/dV_{i,f,c} = sum_b g_{b,c} * ( z_{b,i} * (zV)_{b,f,c} - z_{b,i}^2 * V_{i,f,c} )
            # Compute for each latent dimension f and class c
            # We can do: for each f, grad_V[:,f,c] = z.T @ (g[:,c] * zV[:,f,c]) - z2.T @ (g[:,c] * V[:,f,c]) + L2 * V[:,f,c]
            grad_V = np.zeros_like(V)
            for f in range(K):
                for c in range(C):
                    gc = g[:, c]                           # (B,)
                    zV_fc = zV[:, f, c]                    # (B,)
                    grad_V[:, f, c] = z.T @ (gc * zV_fc) - z2.T @ (gc * V[:, f, c]) + L2 * V[:, f, c]

            grads = [grad_W_lin, grad_V, grad_bias]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export per-byte lookup tables
    # For each feature j, we have encoding matrix E_j (256, K_j)
    # We need L_j (256, C) = E_j @ W_lin[offset_j:offset_j+K_j]
    # and V_j (256, K, C) = E_j @ V[offset_j:offset_j+K_j]  (matrix multiply per class and latent dim)
    L_tables = []
    V_tables = []
    for j in range(d):
        off = offsets[j]
        Kj = enc[j].shape[1]
        Ej = enc[j]                                        # (256, Kj)
        Wj = W_lin[off:off+Kj]                             # (Kj, C)
        Vj = V[off:off+Kj]                                 # (Kj, K, C)
        L_tables.append(Ej @ Wj)                           # (256, C)
        # V table: for each latent f and class c, Ej @ Vj[:,f,c]
        V_table = np.einsum('bi,ikc->bkc', Ej, Vj)         # (256, K, C)
        V_tables.append(V_table)

    # Write weights.bin
    # Header: magic, d, K, C (4 int32)
    # Then for each feature: L_table (256*C floats), V_table (256*K*C floats)
    # Then bias (C floats)
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    for j in range(d):
        out += L_tables[j].astype("<f4").tobytes()
        out += V_tables[j].astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class index.
 * Weights format: magic 0x464D3130, d, K, C; then per feature: L[256][C], V[256][K][C]; then bias[C]. */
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
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad header\n"); return 3; }

    // Expected size: 16 + d * (256*C + 256*K*C) * 4 + C*4
    long expected = 16L + (long)d * (256L * C + 256L * K * C) * 4L + (long)C * 4L;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    // We'll keep pointers to each feature's tables
    const float **L = malloc(d * sizeof(float *));
    const float **V = malloc(d * sizeof(float *));
    for (int j = 0; j < d; j++) {
        L[j] = p; p += 256 * C;
        V[j] = p; p += 256 * K * C;
    }
    const float *bias = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // Allocate accumulation buffers
    float *acc = malloc(C * sizeof(float));
    float *sum_v = malloc(C * K * sizeof(float));
    float *sum_v2 = malloc(C * K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part
        for (int c = 0; c < C; c++) acc[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *Lj = L[j] + xi[j] * C;
            for (int c = 0; c < C; c++) acc[c] += Lj[c];
        }

        // Interaction part: for each class c, compute 0.5 * sum_f (sum_v_f^2 - sum_v2_f)
        // Initialize sum_v and sum_v2 to zero
        for (int c = 0; c < C; c++) {
            for (int f = 0; f < K; f++) {
                sum_v[c * K + f] = 0.0f;
                sum_v2[c * K + f] = 0.0f;
            }
        }
        // Accumulate over features
        for (int j = 0; j < d; j++) {
            const float *Vj = V[j] + xi[j] * K * C; // Vj[f*C + c]
            for (int c = 0; c < C; c++) {
                for (int f = 0; f < K; f++) {
                    float v = Vj[f * C + c];
                    sum_v[c * K + f] += v;
                    sum_v2[c * K + f] += v * v;
                }
            }
        }
        // Add interaction to acc
        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int f = 0; f < K; f++) {
                float sv = sum_v[c * K + f];
                inter += 0.5f * (sv * sv - sum_v2[c * K + f]);
            }
            acc[c] += inter;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(L); free(V); free(acc); free(sum_v); free(sum_v2);
    if (x) free(x);
    return 0;
}
```