```hypothesis
Factorization Machine (FM) with k=8 latent dimensions captures pairwise feature interactions (e.g., education×occupation) crucial for tabular data, adding only ~28K params and ~100 multiply-adds per inference. Expects >0.855 accuracy at ≤900 Ir/item. Fails if dev accuracy ≤0.853 or cost >1000 Ir/item.
```
```python
"""Factorization Machine for tabular label tasks: linear + pairwise interactions via k-dim embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Export: magic 0x464D5442, d, k, C; float32 linear[d][256][C], embed[d][256][k], bias[C]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, L2_EMB, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 1e-4, 64, 600000, 100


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

    # Build per-column encodings (same as label-linear)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)

    # Linear weights: one per encoded dimension per class
    k = sum(E.shape[1] for E in enc)  # total encoded dims
    W_lin = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    # FM embeddings: one k-dim vector per encoded dimension
    W_emb = (rng.normal(0, 0.01, (k, K))).astype(np.float32)

    params = [W_lin, b_lin, W_emb]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute encoded design matrix Z (n x k)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n = Z.shape[0]

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            m = z.shape[0]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(m), yy] -= 1.0
                return (P / m).astype(np.float32)

            # Linear logits
            lin = z @ W_lin + b_lin  # (m, C)

            # FM interaction: 0.5 * sum_{f} sum_{g>f} <v_f, v_g> * z_f * z_g
            # Efficient: (sum v_f z_f)^2 - sum (v_f z_f)^2, all scaled by 0.5
            vz = z @ W_emb  # (m, K)
            fm = 0.5 * ((vz * vz).sum(axis=1, keepdims=True) - (z * z) @ (W_emb * W_emb))  # (m, 1)
            fm = np.tile(fm, (1, C))  # broadcast to classes

            logits = lin + fm
            g = sg(logits)  # (m, C)

            # Gradients
            grad_W_lin = z.T @ g + L2 * W_lin
            grad_b_lin = g.sum(axis=0)
            # d/dW_emb: sum_c g_c * (vz * z[:,:,None] - z[:,:,None]^2 * W_emb)
            # = z.T @ (g summed over c) * vz - (z^2).T @ (W_emb * g_summed?) wait
            # fm = 0.5 * ( (sum_f v_f z_f)^2 - sum_f (v_f z_f)^2 )
            # d_fm/dW_emb = vz * z[:,:,None] - (W_emb * z[:,:,None]^2)
            # grad_W_emb = sum_c g[:,c][:,None] * (vz * z[:,:,None] - W_emb * z[:,:,None]**2).sum over c?
            # Actually g is (m,C), need to multiply each sample's g_c by same derivative
            g_sum = g.sum(axis=1, keepdims=True)  # (m,1)
            grad_W_emb = z.T @ (g_sum * vz) - (z * z).T @ (W_emb * g_sum) + L2_EMB * W_emb

            grads = [grad_W_lin, grad_b_lin, grad_W_emb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export: need per-original-feature lookup tables
    # For each original feature j (0..d-1), 256 values, each has:
    # - linear contribution: enc_j[val] @ W_lin  -> (C,)
    # - embedding: enc_j[val] @ W_emb           -> (K,)
    linear_tables = []
    emb_tables = []
    off = 0
    for j, E in enumerate(enc):
        # E is (256, ej)
        lin_tab = (E @ W_lin[off:off+E.shape[1]]).astype(np.float32)  # (256, C)
        emb_tab = (E @ W_emb[off:off+E.shape[1]]).astype(np.float32)  # (256, K)
        linear_tables.append(lin_tab)
        emb_tables.append(emb_tab)
        off += E.shape[1]

    # Pack: magic, d, K, C; linear[d][256][C]; embed[d][256][K]; bias[C]
    out = struct.pack("<4i", 0x464D5442, d, K, C)
    out += np.stack(linear_tables).astype("<f4").tobytes()
    out += np.stack(emb_tables).astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Weights: magic 0x464D5442, d, K, C; float32 linear[d][256][C], embed[d][256][K], bias[C].
 * Output: one byte class index per record. */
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
    if (nw < 16 || hd[0] != 0x464D5442) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64) { fprintf(stderr, "bad dims\n"); return 3; }

    long expected = 16L
        + 4L * d * 256 * C
        + 4L * d * 256 * K
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *embed = linear + (long)d * 256 * C;
    const float *bias = embed + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_emb = malloc(sizeof(float) * K);
    float *sum_emb2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part + bias
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *lin_j = linear + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += lin_j[c];
        }

        // FM interaction: 0.5 * ( (sum v_f)^2 - sum v_f^2 )
        memset(sum_emb, 0, sizeof(float) * K);
        memset(sum_emb2, 0, sizeof(float) * K);
        for (int j = 0; j < d; j++) {
            const float *emb_j = embed + ((long)j * 256 + xi[j]) * K;
            for (int u = 0; u < K; u++) {
                float v = emb_j[u];
                sum_emb[u] += v;
                sum_emb2[u] += v * v;
            }
        }
        float fm = 0.0f;
        for (int u = 0; u < K; u++) {
            float s = sum_emb[u];
            fm += 0.5f * (s * s - sum_emb2[u]);
        }
        for (int c = 0; c < C; c++) scores[c] += fm;

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```