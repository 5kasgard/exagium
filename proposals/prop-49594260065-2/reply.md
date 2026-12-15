```hypothesis
Family: label-embed-mlp — MLP with learned embeddings (dim=4) for categorical features and z-scored ordinal features, one ReLU layer (H=16). Embeddings replace one-hot, reducing input dimension from ~200 to 38, enabling a wider hidden layer at similar compute. Expects >0.855 accuracy at <1500 Ir/item (beating label-linear 0.8524/719, cheaper than label-mlp16 0.8591/2325). Fails if dev accuracy ≤0.8524 or Ir/item ≥1500.
```
```python
"""label-embed-mlp: MLP with embeddings for categorical features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Embedding dim 4, hidden 16, Adam lr 3e-3, L2 1e-4.
Exports same format as label-linear (H>0): magic 0x54424C31, d, H, C; T[d][256][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

EMBED_DIM = 4
H = 16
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
    types = card["input"]["types"]
    rng = np.random.default_rng(SEED)

    ordinal_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    categorical_idx = [j for j, t in enumerate(types) if t == "categorical"]
    n_ord = len(ordinal_idx)
    n_cat = len(categorical_idx)

    # Ordinal statistics
    ord_mean = np.zeros(n_ord, dtype=np.float64)
    ord_std = np.zeros(n_ord, dtype=np.float64)
    for i, j in enumerate(ordinal_idx):
        v = X[:, j].astype(np.float64)
        ord_mean[i] = v.mean()
        ord_std[i] = v.std() or 1.0

    # Categorical mappings (value -> embedding index, 255 -> unknown)
    cat_maps = []
    cat_sizes = []
    for j in categorical_idx:
        vals = np.unique(X[:, j])
        vals = vals[vals != 255]
        m = np.full(256, len(vals), dtype=np.int32)
        m[vals] = np.arange(len(vals))
        cat_maps.append(m)
        cat_sizes.append(len(vals) + 1)  # +1 for unknown

    # Initialize embeddings
    embeddings = [rng.uniform(-0.1, 0.1, (sz, EMBED_DIM)).astype(np.float32) for sz in cat_sizes]

    total_dim = n_ord + n_cat * EMBED_DIM
    # Xavier init for W1, W2
    W1 = (rng.uniform(-1, 1, (total_dim, H)) * math.sqrt(6.0 / total_dim)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    emb_state = [(np.zeros_like(e), np.zeros_like(e)) for e in embeddings]

    n = X.shape[0]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yy = y[idx]
            bs = len(idx)

            # Build input: [ordinal_zscored, cat_embeddings]
            Z = np.zeros((bs, total_dim), dtype=np.float32)
            for i, j in enumerate(ordinal_idx):
                Z[:, i] = (xb[:, j].astype(np.float32) - ord_mean[i]) / ord_std[i]
            off = n_ord
            for ci, j in enumerate(categorical_idx):
                inds = cat_maps[ci][xb[:, j]]
                Z[:, off:off+EMBED_DIM] = embeddings[ci][inds]
                off += EMBED_DIM

            # Forward
            a = Z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yy] -= 1.0
            grad_out = probs / bs

            # Backprop output
            grad_W2 = h.T @ grad_out + L2 * W2
            grad_b2 = grad_out.sum(0)
            grad_h = grad_out @ W2.T
            grad_a = grad_h * (a > 0)
            grad_W1 = Z.T @ grad_a + L2 * W1
            grad_b1 = grad_a.sum(0)
            grad_Z = grad_a @ W1.T

            # Embedding gradients
            emb_grads = []
            off = n_ord
            for ci, j in enumerate(categorical_idx):
                g = grad_Z[:, off:off+EMBED_DIM]
                eg = np.zeros_like(embeddings[ci])
                inds = cat_maps[ci][xb[:, j]]
                np.add.at(eg, inds, g)
                emb_grads.append(eg + L2 * embeddings[ci])
                off += EMBED_DIM

            # Adam step
            t += 1
            for p, gr, (m, v) in zip(params, [grad_W1, grad_b1, grad_W2, grad_b2], state):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            for e, gr, (m, v) in zip(embeddings, emb_grads, emb_state):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                e -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export T tables
    T = np.zeros((d, 256, H), dtype=np.float32)
    for i, j in enumerate(ordinal_idx):
        for v in range(256):
            z = (v - ord_mean[i]) / ord_std[i]
            T[j, v] = z * W1[i]
    off = n_ord
    for ci, j in enumerate(categorical_idx):
        emb = embeddings[ci]
        W1c = W1[off:off+EMBED_DIM]
        for v in range(256):
            T[j, v] = emb[cat_maps[ci][v]] @ W1c
        off += EMBED_DIM

    out = struct.pack("<4i", 0x54424C31, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). Format: see train.py. */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```