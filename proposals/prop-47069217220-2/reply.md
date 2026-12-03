```hypothesis
Family: label-emb (embedding + linear). Categorical columns get learned embeddings (size 4), ordinal columns are z-scored; a single linear layer on the concatenated vector predicts the two classes. This captures categorical similarity with far fewer parameters than one-hot, so it should match or beat label-linear accuracy (0.8524) while being faster at inference (smaller weight matrix, fewer memory accesses). If dev accuracy is ≤0.8524 or instructions/item exceed label-linear, the idea fails.
```
```python
"""label-emb: embedding + linear for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x454D424C, d, E, C, n_cat, n_ord
  float32 cat_emb[n_cat][256][E]
  float32 ord_mu[n_ord], ord_sd[n_ord]
  float32 W[D][C], b[C]   where D = n_cat*E + n_ord
"""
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]
    d = len(types)

    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    n_cat, n_ord = len(cat_idx), len(ord_idx)
    D = n_cat * E + n_ord

    rng = np.random.default_rng(SEED)

    # Embeddings for categorical columns: (n_cat, 256, E)
    cat_emb = (rng.uniform(-1, 1, (n_cat, 256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)

    # Ordinal statistics
    ord_mu = np.zeros(n_ord, np.float32)
    ord_sd = np.ones(n_ord, np.float32)
    for k, j in enumerate(ord_idx):
        v = X[:, j].astype(np.float64)
        ord_mu[k] = v.mean()
        ord_sd[k] = v.std() or 1.0

    # Linear layer
    W = np.zeros((D, C), np.float32)
    b = np.zeros(C, np.float32)

    # Adam state
    params = [cat_emb, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def build_batch(idx):
        Z = np.zeros((len(idx), D), np.float32)
        for i_cat, j in enumerate(cat_idx):
            Z[:, i_cat * E:(i_cat + 1) * E] = cat_emb[i_cat, X[idx, j]]
        for i_ord, j in enumerate(ord_idx):
            Z[:, n_cat * E + i_ord] = (X[idx, j].astype(np.float32) - ord_mu[i_ord]) / ord_sd[i_ord]
        return Z, y[idx]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    n = len(X)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Z, yy = build_batch(idx)
            logits = Z @ W + b
            g = softmax_grad(logits, yy)                 # (B, C)
            grad_W = Z.T @ g + L2 * W                    # (D, C)
            grad_b = g.sum(axis=0)                       # (C,)
            # Gradient w.r.t. embeddings
            grad_emb = np.zeros_like(cat_emb)            # (n_cat, 256, E)
            for i_cat in range(n_cat):
                cols = slice(i_cat * E, (i_cat + 1) * E)
                # dL/demb = (Z_emb)^T @ g   but Z_emb is just the embedding vectors used
                # We accumulate per category value
                vals = X[idx, cat_idx[i_cat]]
                for v in range(256):
                    mask = (vals == v)
                    if mask.any():
                        grad_emb[i_cat, v] = (Z[mask, cols].T @ g[mask]).sum(axis=1)
                grad_emb[i_cat] += L2 * cat_emb[i_cat]

            grads = [grad_emb, grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = struct.pack("<6i", 0x454D424C, d, E, C, n_cat, n_ord)
    out += cat_emb.astype("<f4").tobytes()
    out += ord_mu.astype("<f4").tobytes()
    out += ord_sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: d bytes (original columns). Output: one byte class index. */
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
    int d = hd[1], E = hd[2], C = hd[3], n_cat = hd[4], n_ord = hd[5];
    if (C != 2 || n_cat + n_ord != d || E != 4) { fprintf(stderr, "bad header\n"); return 3; }
    int D = n_cat * E + n_ord;
    long expected = 24L
        + 4L * n_cat * 256 * E
        + 4L * n_ord * 2
        + 4L * D * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *cat_emb = p; p += n_cat * 256 * E;
    const float *ord_mu = p; p += n_ord;
    const float *ord_sd = p; p += n_ord;
    const float *W = p; p += D * C;
    const float *b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * D);
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        int f = 0;
        for (int c = 0; c < n_cat; c++) {
            const float *emb = cat_emb + ((long)c * 256 + xi[c]) * E;
            for (int e = 0; e < E; e++) feat[f++] = emb[e];
        }
        for (int c = 0; c < n_ord; c++) {
            feat[f++] = (xi[n_cat + c] - ord_mu[c]) / ord_sd[c];
        }

        scores[0] = b[0]; scores[1] = b[1];
        for (int j = 0; j < D; j++) {
            scores[0] += feat[j] * W[j * 2];
            scores[1] += feat[j] * W[j * 2 + 1];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```