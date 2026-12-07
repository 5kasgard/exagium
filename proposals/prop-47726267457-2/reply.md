```hypothesis
We propose "label-emb", an embedding-based linear model. It replaces one-hot encoding with learned embeddings (dimension 4) for categorical features and keeps ordinal features as standardized scalars. This reduces input dimensionality from ~105 to 38, allowing a smaller/faster model while capturing category similarities. It uses the same weights format as label-linear (H=0) but with a different magic number, so inference is identical in cost (table lookups + dot product). We expect it to beat label-linear (0.8524) by learning richer categorical representations, with similar or lower CPU cost. If dev accuracy ≤0.8524 or instructions per item exceed label-linear, the hypothesis fails.
```
```python
"""label-emb: embedding-based linear model for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports weights in label-linear format (H=0) with magic 0x454D4244."""
import json, math, struct, sys

import numpy as np

EMBED_DIM = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x454D4244  # "EMBD" in little-endian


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

    rng = np.random.default_rng(SEED)

    # Identify feature types
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    n_cat = len(cat_idx)
    n_ord = len(ord_idx)

    # Ordinal lookup tables (fixed, not learned)
    ord_tables = {}
    for j in ord_idx:
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        ord_tables[j] = ((np.arange(256, dtype=np.float64) - mu) / sd).astype(np.float32)

    # Embedding tables for categorical features (learned)
    emb_tables = {}
    for j in cat_idx:
        # Xavier initialization for embeddings
        scale = math.sqrt(6.0 / EMBED_DIM)
        emb_tables[j] = rng.uniform(-scale, scale, (256, EMBED_DIM)).astype(np.float32)

    # Build W1 slices: each feature gets a slice of size (dim_j, C)
    # dim_j = EMBED_DIM for categorical, 1 for ordinal
    feature_dims = [EMBED_DIM if j in cat_idx else 1 for j in range(d)]
    D = sum(feature_dims)
    W1 = rng.uniform(-math.sqrt(6.0 / D), math.sqrt(6.0 / D), (D, C)).astype(np.float32)
    b1 = np.zeros(C, np.float32)

    # Adam state
    m_W1 = np.zeros_like(W1)
    v_W1 = np.zeros_like(W1)
    m_b1 = np.zeros_like(b1)
    v_b1 = np.zeros_like(b1)
    # Embedding Adam state
    m_emb = {j: np.zeros_like(emb_tables[j]) for j in cat_idx}
    v_emb = {j: np.zeros_like(emb_tables[j]) for j in cat_idx}

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = len(yb)

            # Build concatenated input matrix (bs x D)
            Z = np.empty((bs, D), dtype=np.float32)
            col = 0
            for j in range(d):
                dim = feature_dims[j]
                if j in cat_idx:
                    Z[:, col:col+dim] = emb_tables[j][xb[:, j]]
                else:
                    Z[:, col] = ord_tables[j][xb[:, j]]
                col += dim

            # Forward
            logits = Z @ W1 + b1
            g = softmax_grad(logits, yb)  # (bs, C)

            # Gradients for W1 and b1
            grad_W1 = Z.T @ g + L2 * W1
            grad_b1 = g.sum(axis=0)

            # Gradients for embeddings
            grad_emb = {j: np.zeros_like(emb_tables[j]) for j in cat_idx}
            gZ = g @ W1.T  # (bs, D)
            col = 0
            for j in range(d):
                dim = feature_dims[j]
                if j in cat_idx:
                    # Scatter-add gZ[:, col:col+dim] into grad_emb[j] at indices xb[:, j]
                    np.add.at(grad_emb[j], xb[:, j], gZ[:, col:col+dim])
                    grad_emb[j] += L2 * emb_tables[j]
                col += dim

            t += 1
            # Adam update for W1, b1
            for param, grad, m, v in [(W1, grad_W1, m_W1, v_W1), (b1, grad_b1, m_b1, v_b1)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            # Adam update for embeddings
            for j in cat_idx:
                gr = grad_emb[j]
                m = m_emb[j]; v = v_emb[j]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                emb_tables[j] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export: compute T tables (d x 256 x C) and b1
    T = np.empty((d, 256, C), dtype=np.float32)
    col = 0
    for j in range(d):
        dim = feature_dims[j]
        W_slice = W1[col:col+dim]
        if j in cat_idx:
            T[j] = emb_tables[j] @ W_slice
        else:
            T[j] = ord_tables[j][:, None] @ W_slice
        col += dim

    # Write weights.bin
    out = struct.pack("<4i", MAGIC, d, 0, C)  # H=0
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Embedding-based linear model for tabular label tasks.
 * Weights format: magic 0x454D4244, d, H=0, C; float32 T[d][256][C], b1[C]. */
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
    if (nw < 16 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (H != 0 || C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```