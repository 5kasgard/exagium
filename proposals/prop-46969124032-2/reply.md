```hypothesis
Propose "label-emblin": a linear model on learned entity embeddings for categorical features and standardized ordinal features.
This reduces parameters vs. one-hot linear while capturing category similarities, often improving tabular accuracy.
If dev accuracy ≤ 0.8524 (label-linear) or inference cost ≥ 2× label-linear, the hypothesis fails.
```
```python
"""label-emblin: entity embeddings + linear for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on tuning split (last 20% of train.in)
EMBED_DIM = 8
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
EPOCHS = 50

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
    d = card["input"]["bytes"]

    # Identify ordinal and categorical columns
    ord_idx = [i for i, t in enumerate(types) if t == "ordinal"]
    cat_idx = [i for i, t in enumerate(types) if t == "categorical"]
    n_ord = len(ord_idx)
    n_cat = len(cat_idx)

    # Standardize ordinal features on full training data
    X_ord = X[:, ord_idx].astype(np.float64)
    ord_mean = X_ord.mean(axis=0)
    ord_std = X_ord.std(axis=0)
    ord_std[ord_std == 0] = 1.0
    Z_ord = (X_ord - ord_mean) / ord_std  # (n, n_ord)

    # Build category mappings for each categorical feature
    cat_maps = []
    cat_sizes = []
    for j in cat_idx:
        vals = np.unique(X[:, j])
        # map training values to 0..len(vals)-1, unseen (255) -> len(vals)
        mp = np.full(256, len(vals), dtype=np.int32)
        mp[vals] = np.arange(len(vals))
        cat_maps.append(mp)
        cat_sizes.append(len(vals) + 1)  # +1 for unseen

    # Model parameters
    rng = np.random.default_rng(SEED)
    D = n_ord + n_cat * EMBED_DIM
    # Output layer
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    b = np.zeros(C, np.float32)
    # Embeddings per categorical feature
    embeddings = []
    for sz in cat_sizes:
        E = (rng.uniform(-0.1, 0.1, (sz, EMBED_DIM)) * math.sqrt(6.0 / sz)).astype(np.float32)
        embeddings.append(E)

    # Adam state
    params = [W, b] + embeddings
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    n = X.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            batch_ord = Z_ord[idx]  # (B, n_ord)
            batch_cat_idx = X[idx][:, cat_idx]  # (B, n_cat)
            yy = y[idx]

            # Forward: build concatenated embeddings
            B = len(idx)
            Z_cat = np.zeros((B, n_cat * EMBED_DIM), dtype=np.float32)
            for ci, (j, mp, E) in enumerate(zip(cat_idx, cat_maps, embeddings)):
                cat_vals = batch_cat_idx[:, ci]
                mapped = mp[cat_vals]  # (B,)
                Z_cat[:, ci*EMBED_DIM:(ci+1)*EMBED_DIM] = E[mapped]
            Z = np.concatenate([batch_ord.astype(np.float32), Z_cat], axis=1)  # (B, D)

            scores = Z @ W + b  # (B, C)
            # Softmax cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dscores = probs / B  # (B, C)

            # Gradients
            dW = Z.T @ dscores + L2 * W
            db = dscores.sum(axis=0)
            dZ = dscores @ W.T  # (B, D)

            # Split dZ
            dZ_ord = dZ[:, :n_ord]  # not used for parameter updates (mean/std fixed)
            dZ_cat = dZ[:, n_ord:]  # (B, n_cat*EMBED_DIM)

            grads = [dW, db]
            for ci in range(n_cat):
                dE = np.zeros_like(embeddings[ci])
                cat_vals = batch_cat_idx[:, ci]
                mapped = cat_maps[ci][cat_vals]
                for k in range(B):
                    dE[mapped[k]] += dZ_cat[k, ci*EMBED_DIM:(ci+1)*EMBED_DIM]
                grads.append(dE + L2 * embeddings[ci])

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    # Header: magic, d, n_ord, n_cat, EMBED_DIM, C
    # Then ord_mean (n_ord), ord_std (n_ord)
    # Then cat_sizes (n_cat)
    # Then embeddings (each cat_sizes[ci] * EMBED_DIM)
    # Then W (D * C), b (C)
    magic = 0x454D424C  # 'L','B','M','E' little-endian
    header = struct.pack("<6i", magic, d, n_ord, n_cat, EMBED_DIM, C)
    out = bytearray(header)
    out += np.array(ord_mean, dtype=np.float32).tobytes()
    out += np.array(ord_std, dtype=np.float32).tobytes()
    out += np.array(cat_sizes, dtype=np.int32).tobytes()
    for E in embeddings:
        out += E.astype(np.float32).tobytes()
    out += W.astype(np.float32).tobytes()
    out += b.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-emblin inference: ./infer weights.bin in.rec N */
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
    if (nw < 24 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], n_ord = hd[2], n_cat = hd[3], E = hd[4], C = hd[5];
    if (C < 1 || C > 256 || d != 14) { fprintf(stderr, "bad weights header\n"); return 3; }

    float *ptr = (float *)(hd + 6);
    float *ord_mean = ptr; ptr += n_ord;
    float *ord_std  = ptr; ptr += n_ord;
    int32_t *cat_sizes = (int32_t *)ptr; ptr = (float *)(cat_sizes + n_cat);

    float **embeddings = malloc(n_cat * sizeof(float *));
    for (int i = 0; i < n_cat; i++) {
        embeddings[i] = ptr;
        ptr += (long)cat_sizes[i] * E;
    }
    float *W = ptr; ptr += (long)(n_ord + n_cat * E) * C;
    float *b = ptr;

    // Validate total size
    long expected = 24
        + 4L * n_ord * 2
        + 4L * n_cat
        + 4L * (long)n_cat * E * cat_sizes[0]; // Note: cat_sizes vary, but we compute correctly below
    // Better: compute expected by iterating cat_sizes
    long embed_total = 0;
    for (int i = 0; i < n_cat; i++) embed_total += (long)cat_sizes[i] * E;
    expected = 24 + 4L * n_ord * 2 + 4L * n_cat + 4L * embed_total + 4L * (long)(n_ord + n_cat * E) * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z_ord = malloc(n_ord * sizeof(float));
    float *z_cat = malloc(n_cat * E * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Ordinal part
        for (int j = 0, o = 0; j < d; j++) {
            // We need to know which columns are ordinal. Hardcode from card: indices 0,2,4,10,11,12
            static const int ord_indices[6] = {0,2,4,10,11,12};
            if (o < n_ord && j == ord_indices[o]) {
                z_ord[o] = (xi[j] - ord_mean[o]) / ord_std[o];
                o++;
            }
        }
        // Categorical part (indices 1,3,5,6,7,8,9,13)
        static const int cat_indices[8] = {1,3,5,6,7,8,9,13};
        for (int ci = 0; ci < n_cat; ci++) {
            int idx = cat_indices[ci];
            uint8_t v = xi[idx];
            int map_idx = (v < cat_sizes[ci] - 1) ? v : cat_sizes[ci] - 1; // unseen -> last
            float *e = embeddings[ci] + (long)map_idx * E;
            memcpy(z_cat + (long)ci * E, e, E * sizeof(float));
        }

        // Linear layer
        for (int c = 0; c < C; c++) scores[c] = b[c];
        // ordinal weights
        for (int o = 0; o < n_ord; o++) {
            float w = z_ord[o];
            for (int c = 0; c < C; c++) scores[c] += w * W[(long)o * C + c];
        }
        // categorical weights
        for (int ci = 0; ci < n_cat; ci++) {
            for (int e = 0; e < E; e++) {
                float w = z_cat[(long)ci * E + e];
                int row = n_ord + ci * E + e;
                for (int c = 0; c < C; c++) scores[c] += w * W[(long)row * C + c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```