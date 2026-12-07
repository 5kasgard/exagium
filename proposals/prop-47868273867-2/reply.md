```hypothesis
Factorization Machines (FM) capture all pairwise feature interactions via low-rank factorization (k=8), crucial for tabular data with categorical features (e.g., education×occupation for income). Adds ~1.2k params over linear; trained with same Adam recipe. Expects >0.855 dev accuracy (beats label-linear 0.8524) at ~2000 Ir/item. Fails if accuracy ≤0.853 or Ir/item >5000.
```
```python
"""Factorization Machine family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin (deterministic: seed 1, single thread)
Encoding per card types: ordinal z-scored, categorical one-hot over training values.
FM: bias_c + Σ w_ic x_i + ½ Σ_f [(Σ v_if x_i)² - Σ v_if² x_i²] for each class c.
Exported as per-byte lookup tables: magic 0x464D5442, d, k, C; float32 T_lin[d][256][C], T_fac[d][256][k], T_fac2[d][256][k], bias[C]."""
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
    d_orig = card["input"]["bytes"]
    types = card["input"]["types"]
    rng = np.random.default_rng(SEED)

    # Build encoders per column (same as label-linear)
    enc = []
    enc_dims = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None]  # (256, 1)
            enc.append(E)
            enc_dims.append(1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            enc_dims.append(len(vals))

    d_enc = sum(enc_dims)
    n = X.shape[0]

    # Initialize FM parameters
    # Linear: W_lin[d_enc, C], bias[C]
    # Factors: V[d_enc, k]
    W_lin = (rng.uniform(-1, 1, (d_enc, C)) * math.sqrt(6.0 / d_enc)).astype(np.float32)
    bias = np.zeros(C, np.float32)
    V = (rng.uniform(-1, 1, (d_enc, K)) * math.sqrt(6.0 / d_enc)).astype(np.float32)

    params = [W_lin, bias, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute encoded design matrix Z (n, d_enc) for training
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    Z2 = Z * Z  # for x_i^2 term (only differs for ordinal)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, z2, yy = Z[idx], Z2[idx], y[idx]
            m = len(yy)

            # Forward
            lin = z @ W_lin + bias  # (m, C)
            zv = z @ V              # (m, K)
            zv2 = z2 @ (V * V)      # (m, K)
            inter = 0.5 * ((zv * zv) - zv2).sum(axis=1, keepdims=True)  # (m, 1)
            scores = lin + inter    # (m, C) broadcast

            # Softmax gradient
            S = scores - scores.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(m), yy] -= 1.0
            g = (P / m).astype(np.float32)  # (m, C)

            # Gradients
            grad_W_lin = z.T @ g + L2 * W_lin
            grad_bias = g.sum(axis=0)

            # dL/d(inter) = g.sum(axis=1) -> (m,)
            g_inter = g.sum(axis=1, keepdims=True)  # (m, 1)
            # d(inter)/d(zv) = zv  -> (m, K)
            g_zv = g_inter * zv                      # (m, K)
            # d(inter)/d(zv2) = -0.5 -> (m, K)
            g_zv2 = -0.5 * g_inter                   # (m, K)

            # d(zv)/dV = z, d(zv2)/dV = 2 * z2 * V
            grad_V = z.T @ g_zv + (z2 * 2 * V[None, :, :]).transpose(1, 0, 2).reshape(d_enc, K) * g_zv2.sum(axis=0)?  # Wrong

            # Let's derive carefully:
            # zv = z @ V  =>  ∂zv_{mk}/∂V_{ik} = z_{mi}
            # zv2 = z2 @ (V*V) => ∂zv2_{mk}/∂V_{ik} = 2 * z2_{mi} * V_{ik}
            # L_inter = ½ Σ_m g_inter_m * (zv_m^2 - zv2_m)  (sum over k implicit in g_inter broadcast)
            # Actually g_inter is (m,1) broadcast to (m,K) for zv and zv2
            # ∂L/∂V_{ik} = Σ_m [g_inter_m * zv_{mk} * z_{mi} + g_inter_m * (-0.5) * 2 * z2_{mi} * V_{ik}]
            # = Σ_m g_inter_m * (zv_{mk} * z_{mi} - z2_{mi} * V_{ik})
            # In matrix form: z.T @ (g_inter * zv) - (z2 * g_inter).T @ V
            g_inter_bcast = g_inter  # (m,1) broadcasts to (m,K)
            grad_V = z.T @ (g_inter_bcast * zv) - (z2 * g_inter_bcast).T @ V
            grad_V += L2 * V

            grads = [grad_W_lin, grad_bias, grad_V]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                p -= LR * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)

    # Build lookup tables per original byte column
    # T_lin[j][v][c] = Σ_e E_j[v,e] * W_lin[offset+e, c]
    # T_fac[j][v][f] = Σ_e E_j[v,e] * V[offset+e, f]
    # T_fac2[j][v][f] = Σ_e E_j[v,e] * V[offset+e, f]^2
    T_lin_list, T_fac_list, T_fac2_list = [], [], []
    off = 0
    for j, E in enumerate(enc):
        dim = enc_dims[j]
        W_slice = W_lin[off:off+dim]
        V_slice = V[off:off+dim]
        T_lin_list.append((E.astype(np.float32) @ W_slice).astype(np.float32))  # (256, C)
        T_fac_list.append((E.astype(np.float32) @ V_slice).astype(np.float32))  # (256, K)
        T_fac2_list.append((E.astype(np.float32) @ (V_slice * V_slice)).astype(np.float32))  # (256, K)
        off += dim

    T_lin = np.stack(T_lin_list).astype("<f4")   # (d, 256, C)
    T_fac = np.stack(T_fac_list).astype("<f4")   # (d, 256, K)
    T_fac2 = np.stack(T_fac2_list).astype("<f4") # (d, 256, K)
    bias = bias.astype("<f4")

    # Write weights.bin
    # Header: magic, d_orig, K, C (all int32)
    # Data: T_lin, T_fac, T_fac2, bias (all float32 little-endian)
    header = struct.pack("<4i", 0x464D5442, d_orig, K, C)
    out = header + T_lin.tobytes() + T_fac.tobytes() + T_fac2.tobytes() + bias.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (argmax). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || hd[0] != 0x464D5442) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || d < 1 || nw != 16 + 4L * ((long)d * 256 * (C + 2 * K) + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T_lin = (const float *)(hd + 4);
    const float *T_fac = T_lin + (long)d * 256 * C;
    const float *T_fac2 = T_fac + (long)d * 256 * K;
    const float *bias = T_fac2 + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        scores[0] = bias[0]; scores[1] = bias[1];
        for (int f = 0; f < K; f++) { sum_v[f] = 0.0f; sum_v2[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin = T_lin + ((long)j * 256 + v) * C;
            const float *fac = T_fac + ((long)j * 256 + v) * K;
            const float *fac2 = T_fac2 + ((long)j * 256 + v) * K;
            scores[0] += lin[0]; scores[1] += lin[1];
            for (int f = 0; f < K; f++) {
                sum_v[f] += fac[f];
                sum_v2[f] += fac2[f];
            }
        }
        for (int f = 0; f < K; f++) {
            float inter = 0.5f * (sum_v[f] * sum_v[f] - sum_v2[f]);
            scores[0] += inter; scores[1] += inter;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```