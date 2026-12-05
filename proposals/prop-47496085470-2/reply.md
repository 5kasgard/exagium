```hypothesis
Family: label-fm (Factorization Machine). FMs model pairwise feature interactions via low-rank embeddings, which are crucial for tabular data like Adult (e.g., education × occupation). A rank-8 FM adds only ~8×D parameters over linear, and inference costs O(k·d) per item (d=14 original features, k=8) using precomputed lookup tables, staying near linear speed. If dev accuracy ≤ 0.8524 (label-linear), the hypothesis fails.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes ordinal as z-scored, categorical as one-hot (unseen=0).
Trains FM with logistic loss, Adam (lr=0.01, L2=1e-4), batch 64, 600k samples.
Exports per-byte lookup tables: linear contribution, factor vector, factor squared norm.
Format: magic 0x464D0001, d, k, C; float32 w0, linear[d*256], factor[d*256*k], fsq[d*256]."""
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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0/1
    n, d = X.shape
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)

    # Build encoding: for each original feature, compute mapping to encoded features
    enc_info = []  # list of dicts per original feature
    encoded_dim = 0
    for j, t in enumerate(card["input"]["types"]):
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            enc_info.append({"type": "ordinal", "mu": mu, "sd": sd, "start": encoded_dim, "num": 1})
            encoded_dim += 1
        else:
            vals = np.unique(X[:, j])
            mapping = {int(v): i for i, v in enumerate(vals)}
            enc_info.append({"type": "categorical", "mapping": mapping, "start": encoded_dim, "num": len(vals)})
            encoded_dim += len(vals)

    # Build dense encoded matrix Z (n x encoded_dim)
    Z = np.zeros((n, encoded_dim), dtype=np.float32)
    for j, info in enumerate(enc_info):
        if info["type"] == "ordinal":
            Z[:, info["start"]] = (X[:, j] - info["mu"]) / info["sd"]
        else:
            for v, idx in info["mapping"].items():
                Z[X[:, j] == v, info["start"] + idx] = 1.0

    # FM parameters
    w0 = np.float32(0.0)
    w = np.zeros(encoded_dim, dtype=np.float32)
    V = (rng.normal(0, 0.01, (encoded_dim, K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    beta1, beta2 = 0.9, 0.999
    eps = 1e-8

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]          # (b, D)
            yy = y[idx]         # (b,)
            b = len(yy)

            # Forward
            linear = w0 + z @ w                          # (b,)
            s_vec = z @ V                                # (b, K)
            z_sq = z * z
            V_sq = V * V
            sum_Vsq_xsq = z_sq @ V_sq                    # (b, K)
            interaction = 0.5 * np.sum(s_vec * s_vec - sum_Vsq_xsq, axis=1)  # (b,)
            score = linear + interaction                  # (b,)
            p = 1.0 / (1.0 + np.exp(-score))             # sigmoid
            grad = (p - yy).astype(np.float32)           # (b,)

            # Gradients
            g_w0 = grad.mean()
            g_w = (grad[:, None] * z).mean(axis=0)       # (D,)
            # dL/dV = grad * (z_i * s_f - V_{i,f} * z_i^2)
            # For batch: (b, D, 1) * (b, 1, K) -> (b, D, K) then mean over b
            # We can compute efficiently:
            # term1 = (grad[:, None, None] * z[:, :, None]) * s_vec[:, None, :]  # (b, D, K)
            # term2 = grad[:, None, None] * V[None, :, :] * z_sq[:, :, None]     # (b, D, K)
            # g_V = (term1 - term2).mean(axis=0)
            # To save memory, compute per feature? D ~ 100, K=8, b=64 -> 64*100*8=51200, fine.
            term1 = grad[:, None, None] * z[:, :, None] * s_vec[:, None, :]
            term2 = grad[:, None, None] * V[None, :, :] * z_sq[:, :, None]
            g_V = (term1 - term2).mean(axis=0)

            # L2 regularization
            g_w += L2 * w
            g_V += L2 * V

            t += 1
            # Adam updates
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)
            # V
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    # Build lookup tables for each original feature j (0..d-1) and each byte value v (0..255)
    linear_table = np.zeros((d, 256), dtype=np.float32)
    factor_table = np.zeros((d, 256, K), dtype=np.float32)
    fsq_table = np.zeros((d, 256), dtype=np.float32)

    for j, info in enumerate(enc_info):
        if info["type"] == "ordinal":
            i = info["start"]
            mu, sd = info["mu"], info["sd"]
            wi = w[i]
            Vi = V[i]          # (K,)
            Vi_sq_norm = np.sum(Vi * Vi)
            for v in range(256):
                x = (v - mu) / sd
                linear_table[j, v] = wi * x
                factor_table[j, v] = Vi * x
                fsq_table[j, v] = Vi_sq_norm * (x * x)
        else:
            mapping = info["mapping"]
            start = info["start"]
            for v in range(256):
                if v in mapping:
                    i = start + mapping[v]
                    linear_table[j, v] = w[i]
                    factor_table[j, v] = V[i]
                    fsq_table[j, v] = np.sum(V[i] * V[i])
                else:
                    # unseen -> zero
                    pass

    # Write weights.bin
    magic = 0x464D0001
    header = struct.pack("<4i", magic, d, K, C)
    out = header
    out += np.array([w0], dtype=np.float32).tobytes()
    out += linear_table.astype("<f4").tobytes()
    out += factor_table.astype("<f4").tobytes()
    out += fsq_table.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (0 or 1). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || K <= 0) { fprintf(stderr, "bad header\n"); return 3; }

    size_t expected = 16 + 4 + 4L * d * 256 * (1 + K + 1);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: %ld vs %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *linear = p + 1;
    const float *factor = linear + (long)d * 256;
    const float *fsq = factor + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *fac_acc = (float *)calloc(K, sizeof(float));
    if (!fac_acc) { fprintf(stderr, "alloc failed\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin = w0;
        float fsq_sum = 0.0f;
        for (int f = 0; f < K; f++) fac_acc[f] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            size_t base = (size_t)j * 256;
            lin += linear[base + v];
            fsq_sum += fsq[base + v];
            const float *fv = factor + (base + v) * K;
            for (int f = 0; f < K; f++) fac_acc[f] += fv[f];
        }

        float inter = 0.0f;
        for (int f = 0; f < K; f++) inter += fac_acc[f] * fac_acc[f];
        inter = 0.5f * (inter - fsq_sum);
        float score = lin + inter;

        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(fac_acc);
    return 0;
}
```