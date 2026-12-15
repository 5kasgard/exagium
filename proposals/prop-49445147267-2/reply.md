```hypothesis
Family: label-emb-linear — linear classifier on learned embeddings for categorical features + z-scored ordinal features.
Why: Adult has 8 categorical columns with many levels; one-hot (label-linear) creates high-dimensional sparse input. Embeddings (dim=4) compress this to dense 38-D vs ~100+ D, reducing inference cost and often improving generalization by sharing stats across categories.
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or Ir/item ≥ 719.
```
```python
"""label-emb-linear: Linear on embeddings for categorical + z-score for ordinal.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  magic=0x454D424C, d, n_ord, n_cat, E, C
  ord_mean[n_ord], ord_std[n_ord]           float32
  cat_emb[n_cat][256][E]                    float32
  W[total_dim][C], b[C]                     float32  (total_dim = n_ord + n_cat*E)
"""
import json, math, struct, sys

import numpy as np

E = 4                       # embedding dim per categorical feature
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 300000, 50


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
    types = card["input"]["types"]
    d = len(types)

    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    n_ord, n_cat = len(ord_idx), len(cat_idx)
    total_dim = n_ord + n_cat * E

    rng = np.random.default_rng(SEED)

    # Ordinal: z-score stats
    ord_mean = X[:, ord_idx].mean(axis=0).astype(np.float32)
    ord_std = X[:, ord_idx].std(axis=0).astype(np.float32)
    ord_std[ord_std == 0] = 1.0

    # Categorical: embeddings (256, E) each, init small
    cat_emb = (rng.normal(0, 0.01, (n_cat, 256, E))).astype(np.float32)

    # Linear weights on concatenated [ord_z, cat_emb_flat]
    W = (rng.normal(0, math.sqrt(2.0 / total_dim), (total_dim, C))).astype(np.float32)
    b = np.zeros(C, np.float32)

    params = [cat_emb, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = len(yb)

            # Forward
            # Ordinal part
            z_ord = ((xb[:, ord_idx].astype(np.float32) - ord_mean) / ord_std)  # [bs, n_ord]
            # Categorical part
            z_cat = cat_emb[np.arange(n_cat), xb[:, cat_idx].T].transpose(1, 0, 2).reshape(bs, -1)  # [bs, n_cat*E]
            z = np.concatenate([z_ord, z_cat], axis=1)  # [bs, total_dim]

            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grad_logits = (probs / bs).astype(np.float32)  # [bs, C]

            # Gradients
            gW = z.T @ grad_logits + L2 * W
            gb = grad_logits.sum(axis=0)
            gz = grad_logits @ W.T  # [bs, total_dim]

            # Split gz to ordinal and categorical
            gz_ord = gz[:, :n_ord]
            gz_cat = gz[:, n_ord:].reshape(bs, n_cat, E)

            # Ordinal stats are fixed (not learned), so no grad for them
            # Categorical embeddings gradient
            gcat_emb = np.zeros_like(cat_emb)
            for ci in range(n_cat):
                np.add.at(gcat_emb[ci], xb[:, cat_idx[ci]], gz_cat[:, ci])

            grads = [gcat_emb, gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights
    # header: magic, d, n_ord, n_cat, E, C
    hdr = struct.pack("<6i", 0x454D424C, d, n_ord, n_cat, E, C)
    body = (
        ord_mean.astype("<f4").tobytes() +
        ord_std.astype("<f4").tobytes() +
        cat_emb.astype("<f4").tobytes() +
        W.astype("<f4").tobytes() +
        b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(hdr + body)


if __name__ == "__main__":
    main()
```
```c
/* label-emb-linear inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class index (argmax).
 * Weights layout (little-endian):
 *   int32 magic=0x454D424C, d, n_ord, n_cat, E, C
 *   float32 ord_mean[n_ord], ord_std[n_ord]
 *   float32 cat_emb[n_cat][256][E]
 *   float32 W[total_dim][C], b[C]   (total_dim = n_ord + n_cat*E)
 */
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
    if (nw < 24 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], n_ord = hd[2], n_cat = hd[3], E = hd[4], C = hd[5];
    int total_dim = n_ord + n_cat * E;
    long expected = 24L
        + 4L * n_ord * 2
        + 4L * n_cat * 256 * E
        + 4L * total_dim * C
        + 4L * C;
    if (C < 1 || C > 256 || nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ord_mean = (const float *)(hd + 6);
    const float *ord_std  = ord_mean + n_ord;
    const float *cat_emb  = ord_std  + n_ord;
    const float *W        = cat_emb  + (long)n_cat * 256 * E;
    const float *b        = W        + (long)total_dim * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * total_dim);
    float *s = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        int w = 0;
        // ordinal: z-score
        for (int j = 0; j < n_ord; j++) {
            z[w++] = (xi[j] - ord_mean[j]) / ord_std[j];
        }
        // categorical: embedding lookup
        for (int ci = 0; ci < n_cat; ci++) {
            const float *emb = cat_emb + ((long)ci * 256 + xi[n_ord + ci]) * E;
            for (int e = 0; e < E; e++) z[w++] = emb[e];
        }

        // linear: s = z @ W + b
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int td = 0; td < total_dim; td++) {
            float zv = z[td];
            if (zv == 0.0f) continue;
            const float *wcol = W + (long)td * C;
            for (int c = 0; c < C; c++) s[c] += zv * wcol[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```