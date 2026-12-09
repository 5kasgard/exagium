```hypothesis
Family: label-embed-linear. Learns small embeddings (E=4) for each categorical feature, normalizes ordinal features, then a linear classifier. Embeddings reduce dimensionality vs one-hot, capture category similarity, and keep inference fast (tiny matvec). Expect to beat label-linear (0.8524) on dev accuracy with similar or lower Ir/item. Failure: dev accuracy ≤ 0.8524 or Ir/item ≥ 719.
```

```python
"""label-embed-linear: embeddings for categorical, linear on top.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

E = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Separate ordinal and categorical features
    ord_idx = [i for i, t in enumerate(types) if t == "ordinal"]
    cat_idx = [i for i, t in enumerate(types) if t == "categorical"]
    n_ord, n_cat = len(ord_idx), len(cat_idx)

    # Ordinal: compute mean, std on training data
    X_ord = X[:, ord_idx].astype(np.float64)
    ord_mean = X_ord.mean(axis=0)
    ord_std = X_ord.std(axis=0)
    ord_std[ord_std == 0] = 1.0
    X_ord_norm = ((X_ord - ord_mean) / ord_std).astype(np.float32)  # (n, n_ord)

    # Categorical: build mappings and embeddings
    cat_maps = []          # list of uint8[256]
    cat_num_cat = []       # list of int
    embeddings = []        # list of (num_cat, E) float32
    cat_indices = np.zeros((n, n_cat), dtype=np.int32)

    for ci, j in enumerate(cat_idx):
        vals = X[:, j]
        uniq = np.unique(vals)
        uniq = uniq[uniq != 255]               # 255 is reserved for unseen
        num_cat = len(uniq) + 1                # +1 for unseen
        cat_num_cat.append(num_cat)
        # mapping from byte value to embedding index
        mp = np.full(256, num_cat - 1, dtype=np.uint8)
        mp[uniq] = np.arange(len(uniq), dtype=np.uint8)
        cat_maps.append(mp)
        cat_indices[:, ci] = mp[vals]
        # initialize embeddings
        emb = (rng.normal(0, 0.01, size=(num_cat, E))).astype(np.float32)
        embeddings.append(emb)

    total_dim = n_ord + n_cat * E

    # Linear layer
    W = (rng.normal(0, 0.01, size=(total_dim, C))).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    # Adam state
    params = embeddings + [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            bs = len(idx)

            # Build feature matrix for this batch
            feats = np.zeros((bs, total_dim), dtype=np.float32)
            feats[:, :n_ord] = X_ord_norm[idx]
            off = n_ord
            for ci in range(n_cat):
                cat_idx_batch = cat_indices[idx, ci]
                feats[:, off:off + E] = embeddings[ci][cat_idx_batch]
                off += E

            # Forward
            scores = feats @ W + b
            max_sc = scores.max(axis=1, keepdims=True)
            exp_sc = np.exp(scores - max_sc)
            probs = exp_sc / exp_sc.sum(axis=1, keepdims=True)

            # Gradient on scores
            grad_sc = probs
            grad_sc[np.arange(bs), y[idx]] -= 1.0
            grad_sc /= bs

            # Gradients
            grad_W = feats.T @ grad_sc + L2 * W
            grad_b = grad_sc.sum(axis=0)
            grad_emb = [np.zeros_like(emb) for emb in embeddings]
            off = n_ord
            for ci in range(n_cat):
                cat_idx_batch = cat_indices[idx, ci]
                # gradient w.r.t. used embedding rows
                g = grad_sc @ W[off:off + E, :].T   # (bs, E)
                np.add.at(grad_emb[ci], cat_idx_batch, g)
                grad_emb[ci] += L2 * embeddings[ci]
                off += E

            grads = grad_emb + [grad_W, grad_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Header: magic, d, C, E, types[d]
    magic = 0x454D424C  # 'EMBL'
    out = bytearray()
    out += struct.pack("<4I", magic, d, C, E)
    out += bytes([0 if t == "ordinal" else 1 for t in types])

    # Per-feature data
    cat_feat_order = []  # indices of categorical features in original order
    for j, t in enumerate(types):
        if t == "ordinal":
            oi = ord_idx.index(j)
            out += struct.pack("<ff", ord_mean[oi], ord_std[oi])
        else:
            ci = cat_idx.index(j)
            cat_feat_order.append(ci)
            num_cat = cat_num_cat[ci]
            out += struct.pack("<I", num_cat)
            out += cat_maps[ci].tobytes()

    # Embeddings for categorical features in original order
    for ci in cat_feat_order:
        out += embeddings[ci].astype("<f4").tobytes()

    # Linear layer
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embed-linear inference: ./infer weights.bin in.rec N */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    unsigned char *xbuf = N ? slurp(argv[2], &nx) : NULL;

    size_t wp = 0;
    #define RD(buf, dst, sz) do { if (wp + (sz) > (size_t)nw) { fprintf(stderr, "truncated weights\n"); return 3; } memcpy(dst, buf + wp, sz); wp += (sz); } while(0)

    uint32_t magic, d, C, E;
    RD(wbuf, &magic, 4);
    RD(wbuf, &d, 4);
    RD(wbuf, &C, 4);
    RD(wbuf, &E, 4);
    if (magic != 0x454D424C) { fprintf(stderr, "bad magic\n"); return 3; }
    if (d != 14 || C != 2 || E != 4) { fprintf(stderr, "unexpected dims\n"); return 3; }

    uint8_t types[14];
    RD(wbuf, types, 14);

    float ord_mean[14] = {0}, ord_std[14] = {1};
    uint32_t cat_num_cat[14] = {0};
    uint8_t cat_map[14][256];
    float *cat_emb[14] = {0};

    // First pass: read per-feature data, allocate embeddings later
    for (int j = 0; j < d; j++) {
        if (types[j] == 0) { // ordinal
            RD(wbuf, &ord_mean[j], 4);
            RD(wbuf, &ord_std[j], 4);
        } else { // categorical
            RD(wbuf, &cat_num_cat[j], 4);
            RD(wbuf, cat_map[j], 256);
        }
    }

    // Second pass: read embeddings for categorical features in original order
    for (int j = 0; j < d; j++) {
        if (types[j] == 1) {
            size_t sz = (size_t)cat_num_cat[j] * E * sizeof(float);
            cat_emb[j] = (float *)malloc(sz);
            RD(wbuf, cat_emb[j], sz);
        }
    }

    // Compute total_dim
    int total_dim = 0;
    for (int j = 0; j < d; j++) total_dim += (types[j] == 0) ? 1 : E;

    // Linear layer
    float *W = (float *)malloc((size_t)total_dim * C * sizeof(float));
    float *b = (float *)malloc(C * sizeof(float));
    RD(wbuf, W, (size_t)total_dim * C * sizeof(float));
    RD(wbuf, b, C * sizeof(float));

    if (wp != (size_t)nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    if (N == 0) return 0; // start-up only

    float features[64]; // max total_dim = 14*4 = 56
    float scores[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(xbuf, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        int idx = 0;
        for (int j = 0; j < d; j++) {
            if (types[j] == 0) {
                features[idx++] = (xi[j] - ord_mean[j]) / ord_std[j];
            } else {
                uint8_t emb_idx = cat_map[j][xi[j]];
                const float *src = cat_emb[j] + (size_t)emb_idx * E;
                memcpy(&features[idx], src, E * sizeof(float));
                idx += E;
            }
        }

        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int f = 0; f < total_dim; f++) sum += features[f] * W[(size_t)f * C + c];
            scores[c] = sum;
        }

        out_byte = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```