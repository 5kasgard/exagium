```hypothesis
Factorization Machine (FM) with k=8 shared latent factors and per-class linear weights.
Models pairwise feature interactions explicitly (crucial for tabular data) while sharing factors across classes for efficiency.
Inference is O(d*k) ≈ 14*8=112 ops/item – faster than label-linear's 14*2=28 but with interaction power.
If dev accuracy ≤ 0.8524 (label-linear), the interaction modeling does not justify the family.
```
```python
"""Factorization Machine family for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding per card types: ordinal z-scored, categorical one-hot over training values.
FM: score_c = bias_c + sum_j T_lin[j][x_j][c] + 0.5*sum_f((sum_j T_fac[j][x_j][f])^2 - sum_j T_fac[j][x_j][f]^2)
Adam lr=1e-2, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100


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

    # Build per-column encoders: for each byte value 0..255, a vector of expanded dims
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
        enc.append(E.astype(np.float32))
        dims.append(E.shape[1])

    # Total expanded dimension
    d_exp = sum(dims)

    # Parameters: linear (d_exp, C), factor (d_exp, K)
    W_lin = (rng.uniform(-1, 1, (d_exp, C)) * math.sqrt(6.0 / d_exp)).astype(np.float32)
    W_fac = (rng.uniform(-1, 1, (d_exp, K)) * math.sqrt(6.0 / d_exp)).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [W_lin, W_fac, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute expanded design matrix Z (n, d_exp)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n = Z.shape[0]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # FM forward: linear + interaction
            lin = z @ W_lin + bias  # (B, C)
            # interaction: 0.5 * sum_f ( (sum_i v_if z_i)^2 - sum_i (v_if z_i)^2 )
            zv = z @ W_fac  # (B, K)
            inter = 0.5 * ((zv * zv).sum(axis=1, keepdims=True) - (z * z) @ (W_fac * W_fac))  # (B, 1)
            logits = lin + inter
            g = softmax_grad(logits, yy)  # (B, C)

            # Gradients
            grad_lin = z.T @ g + L2 * W_lin  # (d_exp, C)
            grad_bias = g.sum(axis=0)  # (C,)

            # Factor gradient: dL/dV = z^T * (g * zv) - z^2^T * (g * V) ??? Let's derive properly.
            # L = sum_c g_c * (sum_f 0.5*( (sum_i v_if z_i)^2 - sum_i v_if^2 z_i^2 ))
            # dL/dv_jf = sum_c g_c * ( zv_f * z_j - v_jf * z_j^2 )
            # In matrix: for each f: z^T * (g * zv_f) - (z^2)^T * (g * V_f) ??? Wait.
            # Actually g is (B,C), zv is (B,K). The interaction term is shared across classes.
            # Score_c = lin_c + inter. So dlogits_c/dinter = 1 for all c.
            # dinter/dv_jf = z_j * zv_f - v_jf * z_j^2
            # dL/dv_jf = sum_b sum_c g_bc * (z_bj * zv_bf - v_jf * z_bj^2)
            # = sum_b z_bj * zv_bf * (sum_c g_bc) - v_jf * sum_b z_bj^2 * (sum_c g_bc)
            g_sum = g.sum(axis=1)  # (B,)
            grad_fac = z.T @ (g_sum[:, None] * zv) - (z * z).T @ (g_sum[:, None] * W_fac) + L2 * W_fac  # (d_exp, K)

            grads = [grad_lin, grad_fac, grad_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export as per-byte lookup tables: T_lin[j][256][C], T_fac[j][256][K], bias[C]
    off = 0
    T_lin_list = []
    T_fac_list = []
    for j, E in enumerate(enc):
        d = dims[j]
        T_lin_list.append((E @ W_lin[off:off + d]).astype(np.float32))
        T_fac_list.append((E @ W_fac[off:off + d]).astype(np.float32))
        off += d

    d = card["input"]["bytes"]
    magic = 0x464D31  # "FM1"
    out = struct.pack("<4i", magic, d, K, C)
    out += np.stack(T_fac_list).astype("<f4").tobytes()
    out += np.stack(T_lin_list).astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte class index (argmax).
 * Weights format: magic(0x464D31), d, K, C; T_fac[d][256][K], T_lin[d][256][C], bias[C] (all float32 LE). */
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * K + (long)d * 256 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *T_fac = (const float *)(hd + 4);
    const float *T_lin = T_fac + (long)d * 256 * K;
    const float *bias = T_lin + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *zv = malloc(sizeof(float) * K);
    float *sc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int f = 0; f < K; f++) zv[f] = 0.0f;
        for (int c = 0; c < C; c++) sc[c] = bias[c];

        for (int j = 0; j < d; j++) {
            const float *fac = T_fac + ((long)j * 256 + xi[j]) * K;
            const float *lin = T_lin + ((long)j * 256 + xi[j]) * C;
            for (int f = 0; f < K; f++) zv[f] += fac[f];
            for (int c = 0; c < C; c++) sc[c] += lin[c];
        }

        float sum_zv2 = 0.0f, sum_z2v2 = 0.0f;
        for (int f = 0; f < K; f++) {
            sum_zv2 += zv[f] * zv[f];
            float acc = 0.0f;
            for (int j = 0; j < d; j++) {
                float v = T_fac[((long)j * 256 + xi[j]) * K + f];
                acc += v * v;
            }
            sum_z2v2 += acc;
        }
        float inter = 0.5f * (sum_zv2 - sum_z2v2);
        for (int c = 0; c < C; c++) sc[c] += inter;

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```