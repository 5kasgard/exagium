```hypothesis
Factorization Machine (label-fm) with rank-8 embeddings per feature value, trained with Adam on log-loss. Uses per-byte lookup tables for linear and embedding terms (like label-linear) enabling fast inference. Captures pairwise feature interactions crucial for tabular data (e.g., education×occupation) at minimal cost. If dev accuracy ≤ label-linear (0.8524) or Ir/item ≥ label-mlp16 (2325), the approach fails.
```
```python
"""Factorization Machine for tabular label tasks with per-byte lookup tables.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. FM: y = w0 + sum w_i x_i + sum_{i<j} <v_i, v_j> x_i x_j.
Ordinal features: z-scoped scalar + vector. Categorical: per-value scalar + vector.
Exported as float32 lookup tables: magic 0x464D0001, d, K, C; lin[d][256], emb[d][256][K], emb_sq[d][256]."""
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
    n, d = X.shape
    C = card["classes"]
    types = card["input"]["types"]
    rng = np.random.default_rng(SEED)

    # Identify ordinal/categorical columns
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]

    # Ordinal statistics
    mu = np.zeros(d, np.float32)
    sd = np.ones(d, np.float32)
    for j in ord_idx:
        v = X[:, j].astype(np.float32)
        mu[j] = v.mean()
        sd[j] = v.std() or 1.0

    # Parameters
    # Ordinal: w_lin[j] (scalar), w_emb[j] (K,)
    # Categorical: w_lin[j] (256,), w_emb[j] (256, K)
    w_lin_ord = rng.normal(0, 0.01, len(ord_idx)).astype(np.float32)
    w_emb_ord = rng.normal(0, 0.01, (len(ord_idx), K)).astype(np.float32)
    w_lin_cat = [np.zeros(256, np.float32) for _ in cat_idx]
    w_emb_cat = [np.zeros((256, K), np.float32) for _ in cat_idx]

    # Adam state
    def make_state(shape):
        return np.zeros(shape, np.float32), np.zeros(shape, np.float32)

    m_wl_ord, v_wl_ord = make_state(w_lin_ord.shape)
    m_we_ord, v_we_ord = make_state(w_emb_ord.shape)
    m_wl_cat = [make_state(w.shape) for w in w_lin_cat]
    m_we_cat = [make_state(w.shape) for w in w_emb_cat]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # Forward
            # Linear part
            lin = np.zeros(B, np.float32)
            for oi, j in enumerate(ord_idx):
                z = (xb[:, j].astype(np.float32) - mu[j]) / sd[j]
                lin += w_lin_ord[oi] * z
            for ci, j in enumerate(cat_idx):
                lin += w_lin_cat[ci][xb[:, j]]

            # Embedding part
            emb = np.zeros((B, K), np.float32)
            for oi, j in enumerate(ord_idx):
                z = (xb[:, j].astype(np.float32) - mu[j]) / sd[j]
                emb += w_emb_ord[oi] * z[:, None]
            for ci, j in enumerate(cat_idx):
                emb += w_emb_cat[ci][xb[:, j]]

            # Interaction
            emb_sq_sum = np.sum(emb * emb, axis=1)
            # Compute per-feature embedding squared sum for subtraction
            feat_emb_sq = np.zeros(B, np.float32)
            for oi, j in enumerate(ord_idx):
                z = (xb[:, j].astype(np.float32) - mu[j]) / sd[j]
                feat_emb_sq += (z * z) * np.sum(w_emb_ord[oi] * w_emb_ord[oi])
            for ci, j in enumerate(cat_idx):
                feat_emb_sq += np.sum(w_emb_cat[ci][xb[:, j]] ** 2, axis=1)

            inter = 0.5 * (emb_sq_sum - feat_emb_sq)
            logits = lin + inter

            # Loss gradient (BCE with logits)
            preds = 1.0 / (1.0 + np.exp(-logits))
            dlogits = (preds - yb).astype(np.float32)  # (B,)

            # Backward
            # Linear gradients
            for oi, j in enumerate(ord_idx):
                z = (xb[:, j].astype(np.float32) - mu[j]) / sd[j]
                grad = np.sum(dlogits * z) + L2 * w_lin_ord[oi]
                m_wl_ord[oi] = 0.9 * m_wl_ord[oi] + 0.1 * grad
                v_wl_ord[oi] = 0.999 * v_wl_ord[oi] + 0.001 * grad * grad
            for ci, j in enumerate(cat_idx):
                # scatter add
                vals = xb[:, j]
                for v in np.unique(vals):
                    mask = (vals == v)
                    grad = np.sum(dlogits[mask]) + L2 * w_lin_cat[ci][v]
                    m, v_adam = m_wl_cat[ci]
                    m[v] = 0.9 * m[v] + 0.1 * grad
                    v_adam[v] = 0.999 * v_adam[v] + 0.001 * grad * grad

            # Embedding gradients
            for oi, j in enumerate(ord_idx):
                z = (xb[:, j].astype(np.float32) - mu[j]) / sd[j]
                # grad for w_emb_ord[oi, k] = sum_i dlogits[i] * (emb[i,k] - w_emb_ord[oi,k]*z[i]) * z[i]
                diff = emb - w_emb_ord[oi] * z[:, None]  # (B, K)
                grad = (dlogits[:, None] * diff * z[:, None]).sum(axis=0) + L2 * w_emb_ord[oi]
                m_we_ord[oi] = 0.9 * m_we_ord[oi] + 0.1 * grad
                v_we_ord[oi] = 0.999 * v_we_ord[oi] + 0.001 * grad * grad
            for ci, j in enumerate(cat_idx):
                vals = xb[:, j]
                for v in np.unique(vals):
                    mask = (vals == v)
                    if not np.any(mask):
                        continue
                    diff = emb[mask] - w_emb_cat[ci][v]  # (M, K)
                    grad = (dlogits[mask, None] * diff).sum(axis=0) + L2 * w_emb_cat[ci][v]
                    m, v_adam = m_we_cat[ci]
                    m[v] = 0.9 * m[v] + 0.1 * grad
                    v_adam[v] = 0.999 * v_adam[v] + 0.001 * grad * grad

            # Adam update
            t += 1
            lr_t = LR * math.sqrt(1 - 0.999 ** t) / (1 - 0.9 ** t)
            w_lin_ord -= lr_t * m_wl_ord / (np.sqrt(v_wl_ord) + 1e-8)
            w_emb_ord -= lr_t * m_we_ord / (np.sqrt(v_we_ord) + 1e-8)
            for ci in range(len(cat_idx)):
                m, v_adam = m_wl_cat[ci]
                w_lin_cat[ci] -= lr_t * m / (np.sqrt(v_adam) + 1e-8)
                m, v_adam = m_we_cat[ci]
                w_emb_cat[ci] -= lr_t * m / (np.sqrt(v_adam) + 1e-8)

    # Build lookup tables for all 256 values per feature
    lin_tab = np.zeros((d, 256), np.float32)
    emb_tab = np.zeros((d, 256, K), np.float32)
    emb_sq_tab = np.zeros((d, 256), np.float32)

    for j in range(d):
        if j in ord_idx:
            oi = ord_idx.index(j)
            for b in range(256):
                z = (b - mu[j]) / sd[j]
                lin_tab[j, b] = w_lin_ord[oi] * z
                emb_tab[j, b] = w_emb_ord[oi] * z
                emb_sq_tab[j, b] = z * z * np.sum(w_emb_ord[oi] * w_emb_ord[oi])
        else:
            ci = cat_idx.index(j)
            lin_tab[j] = w_lin_cat[ci]
            emb_tab[j] = w_emb_cat[ci]
            emb_sq_tab[j] = np.sum(w_emb_cat[ci] ** 2, axis=1)

    # Write weights
    magic = 0x464D0001
    header = struct.pack("<4i", magic, d, K, C)
    body = lin_tab.astype("<f4").tobytes() + emb_tab.astype("<f4").tobytes() + emb_sq_tab.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index 0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * (1 + K + 1));
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *lin = (const float *)(hd + 4);
    const float *emb = lin + (long)d * 256;
    const float *emb_sq = emb + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_acc = calloc(K, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin_sum = 0.0f;
        float emb_sq_sum = 0.0f;
        memset(emb_acc, 0, K * sizeof(float));

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            long base = ((long)j * 256 + v);
            lin_sum += lin[base];
            const float *e = emb + base * K;
            float esq = emb_sq[base];
            for (int u = 0; u < K; u++) emb_acc[u] += e[u];
            emb_sq_sum += esq;
        }

        float inter = 0.0f;
        for (int u = 0; u < K; u++) inter += emb_acc[u] * emb_acc[u];
        inter = 0.5f * (inter - emb_sq_sum);

        float score = lin_sum + inter;
        unsigned char best = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```