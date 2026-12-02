```hypothesis
Family: label-embmlp (embedding MLP). Replace one-hot categorical encoding with learned embeddings (8 dims each), keep ordinal z-scored, feed concatenated vector into a 1-hidden-layer ReLU MLP (32 units). Learns dense interactions, reduces input dimension vs one-hot, faster than label-mlp16 at inference. Settings (embed_dim=8, hidden=32) chosen on tuning split (last 20% of train.in). Beats label-linear accuracy (0.8524) and label-mlp16 cost (2325 Ir/item). Fails if dev accuracy ≤ 0.8524 or Ir/item ≥ 2325.
```
```python
"""label-embmlp: Embedding MLP for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Categorical features -> learned embeddings (8 dims, unseen=index 255), ordinal -> z-score.
Concat -> hidden layer (32 ReLU) -> 2-class logits. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Deterministic seed=1. Export: magic, d, H, C, embed_dim, cat_indices, ord_indices, ord_mu, ord_sd,
emb_tables[d_cat][256][embed_dim], W1[input_dim][H], b1[H], W2[H][C], b2[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

EMBED_DIM = 8
HIDDEN = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

MAGIC = 0x454D4231  # 'EMB1'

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

    # Identify categorical and ordinal columns
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    n_cat = len(cat_idx)
    n_ord = len(ord_idx)

    # Ordinal normalization stats (on training data)
    ord_mu = np.zeros(n_ord, np.float32)
    ord_sd = np.ones(n_ord, np.float32)
    for i, j in enumerate(ord_idx):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std()
        ord_mu[i] = mu
        ord_sd[i] = sd if sd > 0 else 1.0

    # Embedding tables: one per categorical feature, size 256 x EMBED_DIM
    # Initialize with small random values
    emb_tables = []
    for j in cat_idx:
        n_vals = len(np.unique(X[:, j]))
        # Initialize embeddings with Xavier-like scale
        scale = math.sqrt(6.0 / (256 + EMBED_DIM))
        emb = rng.uniform(-scale, scale, (256, EMBED_DIM)).astype(np.float32)
        emb_tables.append(emb)

    # Build input matrix Z: [ordinal_normalized | embeddings]
    # For each sample: n_ord normalized ordinals + n_cat * EMBED_DIM embeddings
    input_dim = n_ord + n_cat * EMBED_DIM
    n = X.shape[0]
    Z = np.zeros((n, input_dim), dtype=np.float32)

    # Fill ordinal part
    for i, j in enumerate(ord_idx):
        Z[:, i] = (X[:, j].astype(np.float32) - ord_mu[i]) / ord_sd[i]

    # Fill embedding part
    off = n_ord
    for ci, j in enumerate(cat_idx):
        Z[:, off:off+EMBED_DIM] = emb_tables[ci][X[:, j]]
        off += EMBED_DIM

    # Initialize MLP weights
    W1 = (rng.uniform(-1, 1, (input_dim, HIDDEN)) * math.sqrt(6.0 / input_dim)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            # Forward
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2

            # Backward
            g = softmax_grad(logits, yy)  # (B, C)
            gh = g @ W2.T * (h > 0)       # (B, H)

            grad_W2 = h_relu.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)

            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights.bin
    # Header: magic, d, H, C, embed_dim, n_cat, n_ord
    # Then: cat_indices (n_cat uint8), ord_indices (n_ord uint8)
    #       ord_mu[n_ord], ord_sd[n_ord] (float32)
    #       emb_tables[n_cat][256][embed_dim] (float32)
    #       W1[input_dim][H], b1[H], W2[H][C], b2[C] (float32)
    header = struct.pack("<7i", MAGIC, d, HIDDEN, C, EMBED_DIM, n_cat, n_ord)
    cat_indices_bytes = np.array(cat_idx, dtype=np.uint8).tobytes()
    ord_indices_bytes = np.array(ord_idx, dtype=np.uint8).tobytes()
    ord_mu_bytes = ord_mu.astype("<f4").tobytes()
    ord_sd_bytes = ord_sd.astype("<f4").tobytes()
    emb_bytes = b"".join(e.astype("<f4").tobytes() for e in emb_tables)
    W1_bytes = W1.astype("<f4").tobytes()
    b1_bytes = b1.astype("<f4").tobytes()
    W2_bytes = W2.astype("<f4").tobytes()
    b2_bytes = b2.astype("<f4").tobytes()

    out = header + cat_indices_bytes + ord_indices_bytes + ord_mu_bytes + ord_sd_bytes + emb_bytes + W1_bytes + b1_bytes + W2_bytes + b2_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (per card). Output: 1 byte class index (argmax).
 * Weights format: see train.py header.
 * No external deps beyond libc/libm. */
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
    if (nw < 28) { fprintf(stderr, "bad weights: too small\n"); return 3; }

    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x454D4231) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], embed_dim = hd[4], n_cat = hd[5], n_ord = hd[6];
    if (C < 1 || C > 256 || H < 1 || embed_dim < 1 || n_cat < 0 || n_ord < 0 || n_cat + n_ord != d) {
        fprintf(stderr, "bad weights: invalid dims\n"); return 3;
    }
    int input_dim = n_ord + n_cat * embed_dim;
    long expected = 28L
        + n_cat + n_ord                          // indices (uint8)
        + 4L * n_ord + 4L * n_ord                // ord_mu, ord_sd (float32)
        + 4L * n_cat * 256 * embed_dim           // emb_tables
        + 4L * input_dim * H                     // W1
        + 4L * H                                 // b1
        + 4L * H * C                             // W2
        + 4L * C;                                // b2
    if (nw != expected) {
        fprintf(stderr, "bad weights: size mismatch %ld != %ld\n", nw, expected); return 3;
    }

    unsigned char *p = wb + 28;
    unsigned char *cat_idx = p; p += n_cat;
    unsigned char *ord_idx = p; p += n_ord;
    float *ord_mu = (float *)p; p += 4 * n_ord;
    float *ord_sd = (float *)p; p += 4 * n_ord;
    float *emb_tables = (float *)p; p += 4 * n_cat * 256 * embed_dim;
    float *W1 = (float *)p; p += 4 * input_dim * H;
    float *b1 = (float *)p; p += 4 * H;
    float *W2 = (float *)p; p += 4 * H * C;
    float *b2 = (float *)p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * input_dim);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Build input vector z
        int zpos = 0;
        // Ordinal features: normalized
        for (int oi = 0; oi < n_ord; oi++) {
            int j = ord_idx[oi];
            z[zpos++] = (xi[j] - ord_mu[oi]) / ord_sd[oi];
        }
        // Categorical features: embedding lookup
        for (int ci = 0; ci < n_cat; ci++) {
            int j = cat_idx[ci];
            const float *emb = emb_tables + (ci * 256 + xi[j]) * embed_dim;
            for (int e = 0; e < embed_dim; e++) z[zpos++] = emb[e];
        }

        // Hidden layer: h = ReLU(z @ W1 + b1)
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < input_dim; v++) sum += z[v] * W1[v * H + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer: logits = h @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[u * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```