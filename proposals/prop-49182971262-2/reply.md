```hypothesis
Family: label-fm (Factorization Machine). Captures pairwise feature interactions via low-rank latent vectors (K=4) added to a linear model, using the same per-byte lookup tables as label-linear for fast inference. Adult has mixed ordinal/categorical features where interactions (e.g., education×occupation) are known to help; FM adds only O(d*C*K) params and ~100 FLOPs/item. Expected to beat label-linear (0.8524) on dev at similar speed (~800 Ir/item). Failure: dev accuracy ≤ 0.8524 or Ir/item > 1500.
```
```python
"""Factorization Machine for tabular label tasks (ported from transfer/families.py).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Encoding: ordinal z-scored, categorical one-hot over training values (fixed, same as label-linear).
Model: score_c = b_c + sum_j T_lin[j][x_j][c] + 0.5*sum_f((sum_j T_fm[j][x_j][c][f])^2 - sum_j T_fm[j][x_j][c][f]^2).
Adam lr=3e-3, L2=1e-4, minibatch=64, epochs=min(100, ceil(600000/n)). K=4 factors.
Export: int32 magic 0x464D4C31, d, C, K; float32 T_lin[d][256][C], T_fm[d][256][C][K], b[C]."""
import json, math, struct, sys

import numpy as np

K = 4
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
    rng = np.random.default_rng(SEED)

    # Build fixed encodings per feature (same as label-linear)
    enc = []
    enc_dim = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None]          # 256 x 1
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float64)
            E[vals, np.arange(len(vals))] = 1.0                # 256 x n_vals
        enc.append(E.astype(np.float32))
        enc_dim.append(E.shape[1])
    k_total = sum(enc_dim)

    # Map each feature's encoding slice in the full k_total vector
    off = 0
    slices = []
    for dim in enc_dim:
        slices.append(slice(off, off + dim))
        off += dim

    # Parameters
    W_lin = (rng.uniform(-1, 1, (k_total, C)) * math.sqrt(6.0 / k_total)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    V = (rng.uniform(-1, 1, (C, K, k_total)) * math.sqrt(6.0 / k_total)).astype(np.float32)

    params = [W_lin, b_lin, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute encoded design matrix Z (n x k_total)
    Z = np.empty((X.shape[0], k_total), dtype=np.float32)
    for j in range(d):
        Z[:, slices[j]] = enc[j][X[:, j]]

    Z2 = Z * Z
    n = Z.shape[0]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]
            z2 = Z2[idx]
            yy = y[idx]
            m = len(yy)

            # Linear scores
            lin = z @ W_lin + b_lin                          # m x C

            # FM scores per class
            fm = np.zeros((m, C), dtype=np.float32)
            v_vals = np.zeros((m, C, K), dtype=np.float32)
            for c in range(C):
                for f in range(K):
                    v = z @ V[c, f]                          # m
                    v2 = z2 @ (V[c, f] * V[c, f])            # m
                    v_vals[:, c, f] = v
                    fm[:, c] += 0.5 * (v * v - v2)

            scores = lin + fm                                # m x C

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            probs[np.arange(m), yy] -= 1.0
            dS = (probs / m).astype(np.float32)              # m x C

            # Gradients
            grad_W = z.T @ dS + L2 * W_lin                   # k x C
            grad_b = dS.sum(axis=0)                          # C
            grad_V = np.zeros_like(V)
            for c in range(C):
                for f in range(K):
                    v = v_vals[:, c, f]
                    # dL/dV = Z.T @ (dS_c * v) - Z2.T @ (dS_c * V_cf) + L2 * V_cf
                    grad_V[c, f] = z.T @ (dS[:, c] * v) - z2.T @ (dS[:, c] * V[c, f]) + L2 * V[c, f]

            grads = [grad_W, grad_b, grad_V]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m1, v1 = state[i]
                m1 *= 0.9; m1 += 0.1 * gr
                v1 *= 0.999; v1 += 0.001 * gr * gr
                p -= LR * (m1 / (1 - 0.9 ** t)) / (np.sqrt(v1 / (1 - 0.999 ** t)) + 1e-8)

    # Export per-byte lookup tables
    # T_lin[j][v][c] = enc[j][v] @ W_lin[slices[j], c]
    # T_fm[j][v][c][f] = enc[j][v] @ V[c, f, slices[j]]
    T_lin = np.zeros((d, 256, C), dtype=np.float32)
    T_fm = np.zeros((d, 256, C, K), dtype=np.float32)
    for j in range(d):
        E = enc[j]                           # 256 x dim_j
        sl = slices[j]
        Wj = W_lin[sl]                       # dim_j x C
        T_lin[j] = E @ Wj                    # 256 x C
        for c in range(C):
            for f in range(K):
                Vj = V[c, f, sl]             # dim_j
                T_fm[j, :, c, f] = E @ Vj    # 256

    # Pack: magic, d, C, K | T_lin | T_fm | b_lin
    header = struct.pack("<4i", 0x464D4C31, d, C, K)
    body = T_lin.astype("<f4").tobytes() + T_fm.astype("<f4").tobytes() + b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte class (argmax). Format: magic 0x464D4C31, d, C, K.
 * Tables: T_lin[d][256][C], T_fm[d][256][C][K], b[C] (all float32 little-endian). */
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
    int d = hd[1], C = hd[2], K = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = (long)d * 256 * C * (1L + K) + C;
    if (nw != 16 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T_lin = (const float *)(hd + 4);
    const float *T_fm = T_lin + (long)d * 256 * C;
    const float *b = T_fm + (long)d * 256 * C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *score = malloc(sizeof(float) * C);
    float *sum_V = malloc(sizeof(float) * C * K);
    float *sum_V2 = malloc(sizeof(float) * C * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int c = 0; c < C; c++)
            for (int f = 0; f < K; f++)
                sum_V[c * K + f] = sum_V2[c * K + f] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin_row = T_lin + ((long)j * 256 + v) * C;
            const float *fm_row = T_fm + ((long)j * 256 + v) * C * K;
            for (int c = 0; c < C; c++) {
                score[c] += lin_row[c];
                for (int f = 0; f < K; f++) {
                    float val = fm_row[c * K + f];
                    sum_V[c * K + f] += val;
                    sum_V2[c * K + f] += val * val;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float fm = 0.0f;
            for (int f = 0; f < K; f++) {
                float sv = sum_V[c * K + f];
                fm += 0.5f * (sv * sv - sum_V2[c * K + f]);
            }
            score[c] += fm;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```