```hypothesis
Family: label-emb (embedding + linear). Categorical features get learned embeddings (size 8), ordinal features are z-scored; concatenated into a linear classifier. This captures categorical similarities that one-hot linear misses, while avoiding the hidden layer of MLP for lower latency. If dev accuracy ≤ label-linear (0.8524) or instructions/item ≥ label-linear (719), the hypothesis fails.
```

```python
"""label-emb: embedding + linear for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes ordinal as z-scored float, categorical as learned embeddings (size E=8).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: magic 0x454D424C, d, E, C, total_dim; then per feature:
  type (0=ordinal,1=categorical), if ordinal: mean,std; if categorical: 256*E floats.
Then linear weight [total_dim, C] and bias [C] (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

E = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x454D424C  # "L B M E" little-endian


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

    # Determine feature info
    cat_indices = [j for j, t in enumerate(types) if t == "categorical"]
    ord_indices = [j for j, t in enumerate(types) if t == "ordinal"]
    n_cat, n_ord = len(cat_indices), len(ord_indices)
    total_dim = n_ord + n_cat * E

    # Precompute ordinal stats
    ord_mean = np.zeros(n_ord, np.float32)
    ord_std = np.ones(n_ord, np.float32)
    for idx, j in enumerate(ord_indices):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std()
        ord_mean[idx] = mu
        ord_std[idx] = sd if sd > 0 else 1.0

    # Initialize embeddings for categorical (256 x E each)
    emb = []
    for j in cat_indices:
        # Xavier uniform for embeddings
        w = rng.uniform(-1, 1, (256, E)).astype(np.float32) * math.sqrt(6.0 / (256 + E))
        emb.append(w)

    # Linear layer
    W = rng.uniform(-1, 1, (total_dim, C)).astype(np.float32) * math.sqrt(6.0 / (total_dim + C))
    b = np.zeros(C, np.float32)

    params = emb + [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def build_batch(idx):
        """Convert indices to concatenated feature matrix (batch, total_dim)."""
        batch_size = len(idx)
        Z = np.zeros((batch_size, total_dim), np.float32)
        col = 0
        # ordinal features
        for idx_ord, j in enumerate(ord_indices):
            Z[:, col] = (X[idx, j].astype(np.float32) - ord_mean[idx_ord]) / ord_std[idx_ord]
            col += 1
        # categorical embeddings
        for idx_cat, j in enumerate(cat_indices):
            Z[:, col:col + E] = emb[idx_cat][X[idx, j]]
            col += E
        return Z

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = build_batch(idx)
            yy = y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)          # (batch, C)
            grad_W = z.T @ g + L2 * W             # (total_dim, C)
            grad_b = g.sum(axis=0)                # (C,)
            # embedding grads
            grad_emb = []
            col = n_ord
            for idx_cat in range(n_cat):
                # accumulate gradient for each embedding row
                ge = np.zeros((256, E), np.float32)
                np.add.at(ge, X[idx, cat_indices[idx_cat]], g @ W[col:col + E].T)
                grad_emb.append(ge)
                col += E

            # Adam update
            all_grads = grad_emb + [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, all_grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<5i", MAGIC, d, E, C, total_dim))
        # feature types
        for t in types:
            f.write(struct.pack("<b", 1 if t == "categorical" else 0))
        # ordinal stats
        for mu, sd in zip(ord_mean, ord_std):
            f.write(struct.pack("<ff", mu, sd))
        # embeddings
        for e in emb:
            f.write(e.astype("<f4").tobytes())
        # linear
        f.write(W.astype("<f4").tobytes())
        f.write(b.astype("<f4").tobytes())


if __name__ == "__main__":
    main()
```

```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index.
 * Weights format (little-endian):
 *   int32 magic=0x454D424C, d, E, C, total_dim
 *   int8 type[d] (0=ordinal,1=categorical)
 *   per ordinal: float mean, float std
 *   per categorical: 256*E floats (embedding matrix row-major)
 *   linear weight: total_dim*C floats (row-major)
 *   linear bias: C floats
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
    unsigned char *wb = slurp(argv[1], &nw);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    const int32_t *hdr = (const int32_t *)wb;
    if (nw < 20 || hdr[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hdr[1], E = hdr[2], C = hdr[3], total_dim = hdr[4];
    if (d < 1 || E < 1 || C < 1 || C > 256 || total_dim < 1) { fprintf(stderr, "bad header\n"); return 3; }

    const int8_t *types = (const int8_t *)(hdr + 5);
    const float *ptr = (const float *)(types + d);

    // ordinal stats
    const float *ord_mean = ptr; ptr += d; // but only ordinal entries used, we'll index carefully
    const float *ord_std = ptr; ptr += d;

    // Actually layout: after types, for each feature in order:
    //   if ordinal: mean, std (2 floats)
    //   if categorical: 256*E floats
    // So we need to walk features sequentially.
    // Let's re-parse properly.
    ptr = (const float *)(types + d);
    float *ord_means = malloc(d * sizeof(float));
    float *ord_stds = malloc(d * sizeof(float));
    const float **cat_emb = malloc(d * sizeof(float*));
    int n_ord = 0, n_cat = 0;
    for (int j = 0; j < d; j++) {
        if (types[j] == 0) { // ordinal
            ord_means[j] = ptr[0];
            ord_stds[j] = ptr[1];
            ptr += 2;
            n_ord++;
        } else { // categorical
            cat_emb[j] = ptr;
            ptr += 256 * E;
            n_cat++;
        }
    }
    // Now ptr points to linear weight
    const float *W = ptr; ptr += (long)total_dim * C;
    const float *b = ptr;

    // Validate total size
    long expected = (long)(5 + d) * 4 +  // header + types
                    n_ord * 8 +          // ordinal mean+std
                    n_cat * 256 * E * 4 + // embeddings
                    total_dim * C * 4 +   // W
                    C * 4;                // b
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *feat = malloc(total_dim * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        int col = 0;
        for (int j = 0; j < d; j++) {
            if (types[j] == 0) { // ordinal
                feat[col++] = (xi[j] - ord_means[j]) / ord_stds[j];
            } else { // categorical
                const float *emb_row = cat_emb[j] + (long)xi[j] * E;
                for (int e = 0; e < E; e++) feat[col++] = emb_row[e];
            }
        }
        // linear
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int t = 0; t < total_dim; t++) {
            float ft = feat[t];
            if (ft != 0.0f) {
                const float *w_col = W + (long)t * C;
                for (int c = 0; c < C; c++) scores[c] += ft * w_col[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```