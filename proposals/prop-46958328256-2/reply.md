```hypothesis
Family: label-emb (embedding + tiny MLP). Categorical features get learned 4-d embeddings (unseen=zero), ordinal features are z-scored scalars. A single ReLU layer of 8 units then projects to 2 classes. This reduces input dimension vs. one-hot (≈38 vs. ≈100), acts as regularization, and keeps inference at ~320 multiply-adds per item – slightly more than linear but far less than mlp16. Expect dev accuracy ≥0.855 (beating linear's 0.8524) with Ir/item <1500. If accuracy ≤0.852 or Ir/item >2000, the approach fails.
```

```python
import json, math, struct, sys
import numpy as np

E = 4          # embedding dim for categorical features
H = 8          # hidden units
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4C424D45   # 'EMBL' little-endian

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
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Build encodings and embedding parameters
    ord_idx = []          # indices of ordinal features
    cat_idx = []          # indices of categorical features
    cat_maps = []         # for each cat feature: value -> index
    cat_embs = []         # embedding matrices (K x E)
    cat_grads = []        # gradient accumulators for embeddings
    ord_enc = []          # for each ordinal: 256-vector of z-scored values

    for j, t in enumerate(types):
        if t == "ordinal":
            ord_idx.append(j)
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            ord_enc.append(((np.arange(256) - mu) / sd).astype(np.float32))
        else:
            cat_idx.append(j)
            vals = np.unique(X[:, j])
            # 255 is reserved for unseen; it shouldn't appear in training
            vals = vals[vals != 255]
            K = len(vals)
            mp = {v: i for i, v in enumerate(vals)}
            cat_maps.append(mp)
            emb = rng.normal(0, 1.0 / math.sqrt(E), (K, E)).astype(np.float32)
            cat_embs.append(emb)
            cat_grads.append(np.zeros_like(emb))

    n_ord = len(ord_idx)
    n_cat = len(cat_idx)
    input_dim = n_ord + n_cat * E
    W1 = rng.normal(0, math.sqrt(6.0 / input_dim), (input_dim, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.normal(0, math.sqrt(6.0 / H), (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2] + cat_embs
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            bs = len(yb)

            # Build batch input Z
            Z = np.empty((bs, input_dim), np.float32)
            col = 0
            for j in ord_idx:
                Z[:, col] = ord_enc[ord_idx.index(j)][xb[:, j]]
                col += 1
            for ci, j in enumerate(cat_idx):
                mp = cat_maps[ci]
                emb = cat_embs[ci]
                for i in range(bs):
                    v = xb[i, j]
                    Z[i, col:col+E] = emb[mp[v]] if v in mp else 0.0
                col += E

            # Forward
            a = Z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grad_logits = (probs / bs).astype(np.float32)

            # Backprop
            grad_h = grad_logits @ W2.T
            grad_a = grad_h * (a > 0)
            grad_W1 = Z.T @ grad_a + L2 * W1
            grad_b1 = grad_a.sum(axis=0)
            grad_W2 = h.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_Z = grad_a @ W1.T

            # Embedding gradients
            col = n_ord
            for ci in range(n_cat):
                g_emb = np.zeros_like(cat_embs[ci])
                for i in range(bs):
                    v = xb[i, cat_idx[ci]]
                    if v in cat_maps[ci]:
                        g_emb[cat_maps[ci][v]] += grad_Z[i, col:col+E]
                cat_grads[ci] += g_emb + L2 * cat_embs[ci]
                col += E

            grads = [grad_W1, grad_b1, grad_W2, grad_b2] + cat_grads

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Build per-byte contribution tables T[d][256][H]
    T = np.zeros((d, 256, H), np.float32)
    # ordinal contributions
    for oi, j in enumerate(ord_idx):
        w = W1[oi, :]   # shape (H,)
        T[j] = ord_enc[oi][:, None] * w[None, :]   # (256, H)
    # categorical contributions
    col = n_ord
    for ci, j in enumerate(cat_idx):
        emb = cat_embs[ci]
        mp = cat_maps[ci]
        W_emb = W1[col:col+E, :]   # (E, H)
        for v in range(256):
            if v in mp:
                T[j, v] = emb[mp[v]] @ W_emb
            else:
                T[j, v] = 0.0
        col += E

    # Write weights
    W = H
    header = struct.pack("<4i", MAGIC, d, H, C)
    body = T.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    if H:
        body += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 16 || hd[0] != 0x4C424D45) { fprintf(stderr, "bad weights\n"); return 3; }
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