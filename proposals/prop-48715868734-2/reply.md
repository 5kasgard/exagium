```hypothesis
Factorization Machine (FM) captures pairwise feature interactions (e.g., education × occupation, capital-gain × hours-per-week) crucial for income prediction, while maintaining O(k) inference via factorized parameters. It extends label-linear with a low-rank interaction term (factor_dim=8), adding only ~250KB to weights. Should beat label-linear (0.8524) by modeling interactions the linear model misses. If dev accuracy ≤0.8524, interactions aren't the key differentiator or factor_dim is too small.
```
```python
"""Factorization Machine for tabular label tasks: linear + pairwise interactions via factorized params.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Encoding per card: ordinal z-scored, categorical one-hot over training values.
FM: y = w0 + sum(w_i x_i) + sum_f 0.5[(sum_i v_{i,f} x_i)^2 - sum_i v_{i,f}^2 x_i^2].
Adam lr 3e-3, L2 1e-4 (linear), L2 1e-3 (factors), minibatch 64, epochs min(100, ceil(600000/n)).
Exports per-byte lookup tables: magic 0x464D3130, d, k, C, F; float32 T[d][256][C], b1[C], VF[d][256][F], VF2[d][256][F]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2_LIN = 1e-4
L2_FM = 1e-3
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
FACTOR_DIM = 8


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

    # Build encoders per column
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])  # (256, 1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)  # (256, n_cat)

    # Expanded feature dimension
    k = sum(E.shape[1] for E in enc)

    # Initialize parameters
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    V = (rng.uniform(-1, 1, (k, FACTOR_DIM)) * math.sqrt(6.0 / k)).astype(np.float32)

    params = [W, b, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute expanded features for all training data
    Z_list = [E[X[:, j]] for j, E in enumerate(enc)]
    Z = np.concatenate(Z_list, axis=1).astype(np.float32)  # (n, k)
    n = Z.shape[0]
    Z_sq = Z * Z

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]          # (B, k)
            z_sq = Z_sq[idx]    # (B, k)
            yy = y[idx]         # (B,)

            # Forward
            linear = z @ W + b                      # (B, C)
            s_f = z @ V                             # (B, F)
            sq_f = z_sq @ (V * V)                   # (B, F)
            fm = 0.5 * np.sum(s_f * s_f - sq_f, axis=1, keepdims=True)  # (B, 1)
            logits = linear + fm                    # (B, C)

            # Softmax + cross-entropy gradient
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)  # (B, C)

            # Gradients
            gW = z.T @ g + L2_LIN * W
            gb = g.sum(axis=0)

            # FM gradients: d/dV = z.T @ (g_fm * s_f) - z_sq.T @ (g_fm * V)
            # where g_fm = sum_c g[:,c] broadcast to (B, F) since fm is same for all classes
            g_fm = g.sum(axis=1, keepdims=True)     # (B, 1) -> broadcast to (B, F)
            gV = z.T @ (g_fm * s_f) - z_sq.T @ (g_fm * V) + L2_FM * V

            grads = [gW, gb, gV]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Build per-byte lookup tables
    # Linear: T[j][v] = enc[j][v] @ W  -> (d, 256, C)
    T = np.zeros((d, 256, C), np.float32)
    off = 0
    for j, E in enumerate(enc):
        T[j] = (E @ W[off:off + E.shape[1]]).astype(np.float32)
        off += E.shape[1]

    # FM: VF[j][v][f] = sum_i V[i,f] * enc[j][v,i]
    #     VF2[j][v][f] = sum_i V[i,f]^2 * enc[j][v,i]^2
    VF = np.zeros((d, 256, FACTOR_DIM), np.float32)
    VF2 = np.zeros((d, 256, FACTOR_DIM), np.float32)
    off = 0
    for j, E in enumerate(enc):
        Vj = V[off:off + E.shape[1]]           # (n_enc, F)
        Vj_sq = Vj * Vj
        # E is (256, n_enc), Vj is (n_enc, F) -> VF[j] = E @ Vj (256, F)
        VF[j] = (E @ Vj).astype(np.float32)
        # For VF2: need E_sq @ Vj_sq where E_sq[i,v] = E[v,i]^2
        E_sq = E * E
        VF2[j] = (E_sq @ Vj_sq).astype(np.float32)
        off += E.shape[1]

    # Pack weights
    out = struct.pack("<5i", 0x464D3130, d, k, C, FACTOR_DIM)
    out += T.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += VF.astype("<f4").tobytes()
    out += VF2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class index (argmax).
 * Weights format: magic 0x464D3130, d, k, C, F; float32 T[d][256][C], b1[C], VF[d][256][F], VF2[d][256][F].
 * Logits_c = b1[c] + sum_j T[j][x_j][c] + sum_f 0.5*(s_f^2 - sq_f)
 *   where s_f = sum_j VF[j][x_j][f], sq_f = sum_j VF2[j][x_j][f]. */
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
    if (nw < 20 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3], F = hd[4];
    if (C < 1 || C > 256 || F < 1 || F > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 + 4L * ((long)d * 256 * C + C + (long)d * 256 * F * 2);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)d * 256 * C;
    const float *VF = b1 + C;
    const float *VF2 = VF + (long)d * 256 * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s_f = calloc(F, sizeof(float));
    float *sq_f = calloc(F, sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t klen; const unsigned char *xi = next_rec(x, nx, &pos, &klen);
        if ((int)klen != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, klen, d); return 3; }

        for (int c = 0; c < C; c++) logits[c] = b1[c];
        for (int f = 0; f < F; f++) { s_f[f] = 0.0f; sq_f[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *Tjv = T + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) logits[c] += Tjv[c];

            const float *VFjv = VF + ((long)j * 256 + v) * F;
            const float *VF2jv = VF2 + ((long)j * 256 + v) * F;
            for (int f = 0; f < F; f++) {
                s_f[f] += VFjv[f];
                sq_f[f] += VF2jv[f];
            }
        }

        for (int f = 0; f < F; f++) {
            float fm = 0.5f * (s_f[f] * s_f[f] - sq_f[f]);
            for (int c = 0; c < C; c++) logits[c] += fm;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(s_f); free(sq_f); free(logits);
    return 0;
}
```