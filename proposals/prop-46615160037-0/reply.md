```hypothesis
Family: label-emblinear — linear classifier with learned embeddings for categorical features (ordinal stay z-scored).  
Why: Adult has 8 categorical columns; one-hot expands to hundreds of dims. Low-rank embeddings (dim=8) drastically cut parameters, act as strong regularization, and preserve linear speed.  
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or Ir/item ≥ 1000.
```

```python
"""label-emblinear: linear model with learned embeddings for categorical features.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Ordinal columns: z-scored per training quantile bins (0-255). Categorical columns: learned embedding per category index (0-255, 255=unseen).
Adam lr=3e-3, L2=1e-4, minibatch=64, epochs=min(100, ceil(600000/n)).
Export: magic 0x454D424C, d, E, C; float32 ord_mu[d_ord], ord_sd[d_ord], cat_emb[d_cat][256][E], W[E*d_cat + d_ord][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
EMB_DIM = 8  # embedding size per categorical feature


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

    # Identify ordinal vs categorical columns
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    d_ord, d_cat = len(ord_idx), len(cat_idx)
    E = EMB_DIM

    rng = np.random.default_rng(SEED)

    # Ordinal preprocessing: z-score per column over 256 bins
    ord_mu = np.zeros(d_ord, np.float32)
    ord_sd = np.ones(d_ord, np.float32)
    for ii, j in enumerate(ord_idx):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std()
        ord_mu[ii] = mu
        ord_sd[ii] = sd if sd > 0 else 1.0

    # Categorical embeddings: (d_cat, 256, E)
    cat_emb = (rng.uniform(-1, 1, (d_cat, 256, E)) * math.sqrt(6.0 / (256 * E))).astype(np.float32)

    # Output layer: input dim = d_ord + d_cat * E
    in_dim = d_ord + d_cat * E
    W = np.zeros((in_dim, C), np.float32)
    b = np.zeros(C, np.float32)

    params = [cat_emb, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Training loop
    n = X.shape[0]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    def forward(Xb):
        """Xb: (bs, d) uint8 -> (bs, in_dim) float32"""
        bs = Xb.shape[0]
        feat = np.zeros((bs, in_dim), np.float32)
        # ordinal part
        for ii, j in enumerate(ord_idx):
            feat[:, ii] = (Xb[:, j].astype(np.float32) - ord_mu[ii]) / ord_sd[ii]
        # categorical embeddings
        off = d_ord
        for ci, j in enumerate(cat_idx):
            idx = Xb[:, j]
            feat[:, off:off+E] = cat_emb[ci, idx]
            off += E
        return feat

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            feat = forward(Xb)
            logits = feat @ W + b
            g = softmax_grad(logits, yb)  # (bs, C)

            # Gradients
            grad_W = feat.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grad_emb = np.zeros_like(cat_emb)
            off = d_ord
            for ci, j in enumerate(cat_idx):
                # g: (bs, C), W_cat: (E, C) -> grad_feat_cat: (bs, E)
                W_cat = W[off:off+E]
                grad_feat_cat = g @ W_cat.T  # (bs, E)
                idx = Xb[:, j]
                for b_i in range(len(idx)):
                    grad_emb[ci, idx[b_i]] += grad_feat_cat[b_i]
                grad_emb[ci] += L2 * cat_emb[ci]
                off += E

            grads = [grad_emb, grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic, d, E, C
    out = struct.pack("<4i", 0x454D424C, d, E, C)
    # ord_mu, ord_sd
    out += ord_mu.astype("<f4").tobytes()
    out += ord_sd.astype("<f4").tobytes()
    # cat_emb: (d_cat, 256, E) -> flatten
    out += cat_emb.astype("<f4").tobytes()
    # W: (in_dim, C), b: (C,)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emblinear inference: ./infer weights.bin in.rec N
 * Input record: d bytes (ordinal + categorical). Output: 1 byte class index.
 * Weights layout (little-endian):
 *   int32 magic=0x454D424C, d, E, C
 *   float32 ord_mu[d_ord], ord_sd[d_ord]
 *   float32 cat_emb[d_cat][256][E]
 *   float32 W[in_dim][C], b[C]   where in_dim = d_ord + d_cat*E
 * Ordinal columns are z-scored; categorical columns use embedding lookup. */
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
    if (nw < 16 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (C < 1 || C > 256 || E < 1 || E > 64 || d < 1 || d > 256) {
        fprintf(stderr, "bad header dims\n"); return 3;
    }

    // Types from card (fixed for adult task)
    // ordinal: 0,2,4,10,11,12  (6 columns)
    // categorical: 1,3,5,6,7,8,9,13  (8 columns)
    static const int ord_idx[6] = {0, 2, 4, 10, 11, 12};
    static const int cat_idx[8] = {1, 3, 5, 6, 7, 8, 9, 13};
    int d_ord = 6, d_cat = 8;
    int in_dim = d_ord + d_cat * E;

    // Validate file size
    long expected = 16
        + 4L * d_ord * 2          // ord_mu, ord_sd
        + 4L * d_cat * 256 * E    // cat_emb
        + 4L * in_dim * C         // W
        + 4L * C;                 // b
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *ord_mu = ptr; ptr += d_ord;
    const float *ord_sd = ptr; ptr += d_ord;
    const float *cat_emb = ptr; ptr += (long)d_cat * 256 * E;
    const float *W = ptr; ptr += (long)in_dim * C;
    const float *b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * in_dim);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Ordinal features
        for (int ii = 0; ii < d_ord; ii++) {
            feat[ii] = (xi[ord_idx[ii]] - ord_mu[ii]) / ord_sd[ii];
        }
        // Categorical embeddings
        int off = d_ord;
        for (int ci = 0; ci < d_cat; ci++) {
            const float *emb = cat_emb + ((long)ci * 256 + xi[cat_idx[ci]]) * E;
            for (int e = 0; e < E; e++) feat[off++] = emb[e];
        }

        // Linear output
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < in_dim; f++) {
            float fv = feat[f];
            if (fv != 0.0f) {
                const float *wf = W + (long)f * C;
                for (int c = 0; c < C; c++) scores[c] += fv * wf[c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```