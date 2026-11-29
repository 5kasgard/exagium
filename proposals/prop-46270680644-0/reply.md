```hypothesis
Family: label-emb (embedding-based linear model). Categorical features get learned embeddings (dim 8), ordinal features are z-scored; a single linear layer on the concatenated vector is trained with Adam. This reduces dimensionality vs one-hot, captures category similarities, and should exceed label-linear's 0.8524 accuracy. If dev accuracy ≤ 0.8524, the embeddings add no value here.
```
```python
"""label-emb: embedding + linear for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports same format as label-linear (magic 0x54424C31, d, H=0, C, T[d][256][C], b1[C])."""
import json, math, struct, sys

import numpy as np

E = 8                 # embedding dimension for each categorical feature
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
    types = card["input"]["types"]
    d = X.shape[1]

    rng = np.random.default_rng(SEED)

    # Identify ordinal/categorical columns
    ordinal_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    n_ord = len(ordinal_idx)
    n_cat = len(cat_idx)

    # Compute ordinal scaling (z-score)
    ord_mean = np.zeros(n_ord, dtype=np.float64)
    ord_std = np.ones(n_ord, dtype=np.float64)
    for i, j in enumerate(ordinal_idx):
        v = X[:, j].astype(np.float64)
        ord_mean[i] = v.mean()
        ord_std[i] = v.std() or 1.0

    # Embedding matrices: one per categorical feature, shape (256, E)
    emb = [rng.uniform(-1, 1, (256, E)).astype(np.float32) * math.sqrt(6.0 / (256 + E)) for _ in range(n_cat)]

    # Linear weights: input dim = n_ord + n_cat * E, output dim = C
    D = n_ord + n_cat * E
    W = rng.uniform(-1, 1, (D, C)).astype(np.float32) * math.sqrt(6.0 / D)
    b = np.zeros(C, dtype=np.float32)

    # Adam state
    params = emb + [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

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
            xi = X[idx]
            yy = y[idx]
            bs = len(idx)

            # Build batch design matrix Z (bs x D)
            Z = np.empty((bs, D), dtype=np.float32)
            # Ordinal part
            for i, j in enumerate(ordinal_idx):
                Z[:, i] = ((xi[:, j].astype(np.float32) - ord_mean[i]) / ord_std[i])
            # Categorical embeddings
            off = n_ord
            for k, j in enumerate(cat_idx):
                Z[:, off:off + E] = emb[k][xi[:, j]]
                off += E

            logits = Z @ W + b
            g = softmax_grad(logits, yy)                 # (bs, C)
            grad_W = Z.T @ g + L2 * W                    # (D, C)
            grad_b = g.sum(axis=0)                       # (C,)
            grad_emb = [np.zeros_like(e) for e in emb]   # list of (256, E)

            # Backprop into embeddings
            off = n_ord
            for k in range(n_cat):
                g_emb = g @ W[off:off + E].T              # (bs, E)
                # Accumulate gradients per category index
                cats = xi[:, cat_idx[k]]
                for i_cat in range(256):
                    mask = (cats == i_cat)
                    if mask.any():
                        grad_emb[k][i_cat] = g_emb[mask].sum(axis=0)
                off += E

            grads = grad_emb + [grad_W, grad_b]

            # Adam update
            t = 1  # we'll use a global step counter
            # We'll maintain a global step outside; but for simplicity, use a single t per batch
            # Actually label-linear uses a global t. We'll do the same.
            # We'll keep a global step variable.
            # Let's restructure: move t outside loops.
            pass

    # We need a global step for Adam bias correction. Let's redo training loop with global t.

    # Re-initialize for clarity
    emb = [rng.uniform(-1, 1, (256, E)).astype(np.float32) * math.sqrt(6.0 / (256 + E)) for _ in range(n_cat)]
    W = rng.uniform(-1, 1, (D, C)).astype(np.float32) * math.sqrt(6.0 / D)
    b = np.zeros(C, dtype=np.float32)
    params = emb + [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi = X[idx]
            yy = y[idx]
            bs = len(idx)

            Z = np.empty((bs, D), dtype=np.float32)
            for i, j in enumerate(ordinal_idx):
                Z[:, i] = ((xi[:, j].astype(np.float32) - ord_mean[i]) / ord_std[i])
            off = n_ord
            for k, j in enumerate(cat_idx):
                Z[:, off:off + E] = emb[k][xi[:, j]]
                off += E

            logits = Z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = Z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grad_emb = [np.zeros_like(e) for e in emb]

            off = n_ord
            for k in range(n_cat):
                g_emb = g @ W[off:off + E].T
                cats = xi[:, cat_idx[k]]
                # vectorized accumulation
                for i_cat in range(256):
                    mask = (cats == i_cat)
                    if mask.any():
                        grad_emb[k][i_cat] = g_emb[mask].sum(axis=0)
                off += E

            grads = grad_emb + [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Build lookup tables T[14][256][C]
    T = np.zeros((d, 256, C), dtype=np.float32)
    # Ordinal
    for i, j in enumerate(ordinal_idx):
        for v in range(256):
            x = (v - ord_mean[i]) / ord_std[i]
            T[j, v] = x * W[i]
    # Categorical
    off = n_ord
    for k, j in enumerate(cat_idx):
        for c in range(256):
            T[j, c] = emb[k][c] @ W[off:off + E]
        off += E

    # Write weights.bin (same format as label-linear with H=0)
    magic = 0x54424C31
    H = 0
    W_dim = C  # since H=0
    out = struct.pack("<4i", magic, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-emb infer: identical to label-linear because weights format is the same (H=0). */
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