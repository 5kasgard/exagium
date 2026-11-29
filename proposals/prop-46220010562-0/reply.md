```hypothesis
Family: label-emb-mlp. Replaces one-hot encoding of categorical features with learned embeddings (size 4) before a single ReLU hidden layer (16 units). This reduces input dimensionality vs. label-mlp16, should improve generalization on sparse categoricals, and matches label-linear's inference cost (same folded-table format). If dev accuracy ≤ 0.855 or instructions/item ≥ 2500, the approach does not justify its complexity.
```
```python
import json, math, struct, sys
import numpy as np

# hyperparameters
E = 4          # embedding size for categorical features
H = 16         # hidden layer size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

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

    # split features
    ord_idx = [i for i, t in enumerate(types) if t == "ordinal"]
    cat_idx = [i for i, t in enumerate(types) if t == "categorical"]
    n_ord, n_cat = len(ord_idx), len(cat_idx)

    rng = np.random.default_rng(SEED)

    # fixed ordinal embeddings: normalized quantile bin (256,1)
    ord_emb = []
    for j in ord_idx:
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        emb = (np.arange(256, dtype=np.float32) - mu) / sd
        emb[255] = 0.0  # unseen bin (should not occur)
        ord_emb.append(emb[:, None])  # (256,1)

    # learned categorical embeddings: (256, E) each
    cat_emb = [rng.normal(0, 1/math.sqrt(E), (256, E)).astype(np.float32) for _ in cat_idx]

    # first-layer weights per feature: ordinal (1,H), categorical (E,H)
    W1_ord = [rng.normal(0, math.sqrt(6.0/1), (1, H)).astype(np.float32) for _ in ord_idx]
    W1_cat = [rng.normal(0, math.sqrt(6.0/E), (E, H)).astype(np.float32) for _ in cat_idx]

    # second layer
    W2 = rng.normal(0, math.sqrt(6.0/H), (H, C)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    b2 = np.zeros(C, np.float32)

    # pack all parameters for Adam
    params = W1_ord + W1_cat + [b1, W2, b2] + cat_emb
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            B = len(idx)

            # build batch input Z (B, total_dim) and keep track of slices
            Z_parts = []
            slices = []
            dim = 0
            for j in ord_idx:
                vals = xb[:, j]
                Z_parts.append(ord_emb[ord_idx.index(j)][vals])  # (B,1)
                slices.append((dim, dim+1))
                dim += 1
            for j in cat_idx:
                vals = xb[:, j]
                Z_parts.append(cat_emb[cat_idx.index(j)][vals])  # (B,E)
                slices.append((dim, dim+E))
                dim += E
            Z = np.concatenate(Z_parts, axis=1)  # (B, dim)

            # forward
            a = Z @ np.vstack(W1_ord + W1_cat) + b1  # (B, H)
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yb)  # (B, C)

            # backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = g @ W2.T * (a > 0)  # (B, H)

            # gradient w.r.t. Z
            W1_all = np.vstack(W1_ord + W1_cat)  # (dim, H)
            gZ = gh @ W1_all.T  # (B, dim)

            grads = []
            # gradients for W1_ord, W1_cat
            for (start, end), w in zip(slices, W1_ord + W1_cat):
                grads.append(Z[:, start:end].T @ gh + L2 * w)
            grads.append(gh.sum(0))  # b1
            grads.append(grad_W2)
            grads.append(grad_b2)
            # gradients for cat_emb
            for ci, (start, end) in enumerate(slices[n_ord:]):
                gZ_cat = gZ[:, start:end]  # (B, E)
                idxs = xb[:, cat_idx[ci]]
                grad_emb = np.zeros((256, E), np.float32)
                np.add.at(grad_emb, idxs, gZ_cat)
                grads.append(grad_emb)

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # fold first layer into per-feature lookup tables T_j (256, H)
    T = []
    for j in range(d):
        if j in ord_idx:
            oi = ord_idx.index(j)
            Tj = ord_emb[oi] @ W1_ord[oi]  # (256,1) @ (1,H) -> (256,H)
        else:
            ci = cat_idx.index(j)
            Tj = cat_emb[ci] @ W1_cat[ci]  # (256,E) @ (E,H) -> (256,H)
        T.append(Tj.astype(np.float32))

    # export: magic, d, H, C, then T[d][256][H], b1[H], W2[H][C], b2[C]
    magic = 0x454D424C  # "LBME"
    out = struct.pack("<4i", magic, d, H, C)
    out += np.stack(T).astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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
    if (nw < 16 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H);
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int h = 0; h < H; h++) acc[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += t[h];
        }
        for (int h = 0; h < H; h++) if (acc[h] < 0.0f) acc[h] = 0.0f;
        for (int c = 0; c < C; c++) sc[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float ah = acc[h];
            for (int c = 0; c < C; c++) sc[c] += ah * W2[(long)h * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```