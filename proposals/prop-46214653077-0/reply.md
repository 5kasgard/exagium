```hypothesis
Family: label-embedding-mlp. Learned 8-d embeddings for each of the 8 categorical features, z-scored scalars for the 6 ordinal features, concatenated into a 70-d vector fed to a 32-unit ReLU hidden layer and a 2-class linear head. This captures pairwise interactions cheaply and should beat label-linear (0.8524) on accuracy while staying well below label-gbdt's CPU cost. If dev accuracy ≤ 0.855 the extra parameters are not justified.
```

```python
"""label-embedding-mlp: embeddings + 1-hidden-layer MLP for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

EMB_DIM = 8
HIDDEN = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4C424D45  # 'L','B','M','E' little-endian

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
    d = card["input"]["bytes"]
    cat_idx = [i for i, t in enumerate(types) if t == "categorical"]
    ord_idx = [i for i, t in enumerate(types) if t == "ordinal"]
    n_cat, n_ord = len(cat_idx), len(ord_idx)
    inp_dim = n_cat * EMB_DIM + n_ord

    rng = np.random.default_rng(SEED)

    # Embeddings: one 256 x EMB_DIM per categorical feature
    emb = (rng.uniform(-1, 1, (n_cat, 256, EMB_DIM)) * math.sqrt(6.0 / 256)).astype(np.float32)

    # Ordinal normalization stats (fixed)
    ord_mean = X[:, ord_idx].mean(axis=0).astype(np.float32)
    ord_std  = X[:, ord_idx].std(axis=0).astype(np.float32)
    ord_std[ord_std == 0] = 1.0

    # MLP weights
    W1 = (rng.uniform(-1, 1, (inp_dim, HIDDEN)) * math.sqrt(6.0 / inp_dim)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]                 # (B, d)
            yb = y[idx]                 # (B,)
            B = len(idx)

            # Build input matrix
            inp = np.empty((B, inp_dim), np.float32)
            # categorical embeddings
            off = 0
            for ci, c in enumerate(cat_idx):
                inp[:, off:off+EMB_DIM] = emb[ci, xb[:, c]]
                off += EMB_DIM
            # ordinal z-scored
            ord_vals = (xb[:, ord_idx].astype(np.float32) - ord_mean) / ord_std
            inp[:, off:] = ord_vals

            # Forward
            h = inp @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B

            # Backprop
            g_W2 = h_relu.T @ probs + L2 * W2
            g_b2 = probs.sum(axis=0)
            g_h_relu = probs @ W2.T
            g_h = g_h_relu * (h > 0)
            g_W1 = inp.T @ g_h + L2 * W1
            g_b1 = g_h.sum(axis=0)
            g_inp = g_h @ W1.T

            # Embedding gradients (scatter-add)
            g_emb = np.zeros_like(emb)
            off = 0
            for ci, c in enumerate(cat_idx):
                np.add.at(g_emb[ci], xb[:, c], g_inp[:, off:off+EMB_DIM])
                off += EMB_DIM
            # ordinal gradients not needed (stats fixed)

            grads = [g_emb, g_W1, g_b1, g_W2, g_b2]

            # Adam update
            t = 1  # we'll use a global step counter
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            t += 1

    # Write weights.bin
    # Header: magic, d, n_cat, n_ord, EMB_DIM, HIDDEN, C, feature_types[14]
    header = struct.pack("<7I", MAGIC, d, n_cat, n_ord, EMB_DIM, HIDDEN, C)
    header += bytes([1 if t == "categorical" else 0 for t in types])

    # Embeddings (n_cat * 256 * EMB_DIM floats)
    emb_bytes = emb.astype("<f4").tobytes()
    # Ordinal stats (n_ord * 2 floats: mean, std)
    ord_stats = np.stack([ord_mean, ord_std], axis=1).astype("<f4").tobytes()
    # MLP weights
    mlp_bytes = W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes() + \
                W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(header + emb_bytes + ord_stats + mlp_bytes)

if __name__ == "__main__":
    main()
```

```c
/* label-embedding-mlp inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (fixed). Output record: 1 byte class index.
 * Weights format: see train.py. */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 32) { fprintf(stderr, "weights too small\n"); return 3; }

    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x4C424D45) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], n_cat = hdr[2], n_ord = hdr[3], emb_dim = hdr[4], hidden = hdr[5], C = hdr[6];
    if (d != 14 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    const unsigned char *ft = wb + 28;                 // feature types[14]
    const float *emb = (const float *)(ft + 14);       // n_cat * 256 * emb_dim
    const float *ord_stats = emb + (long)n_cat * 256 * emb_dim; // n_ord * 2
    const float *W1 = ord_stats + (long)n_ord * 2;
    const float *b1 = W1 + (long)(n_cat * emb_dim + n_ord) * hidden;
    const float *W2 = b1 + hidden;
    const float *b2 = W2 + (long)hidden * C;

    long expected = 28 + 4L * ((long)n_cat * 256 * emb_dim + (long)n_ord * 2 +
                               (long)(n_cat * emb_dim + n_ord) * hidden + hidden +
                               (long)hidden * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *inp = malloc(sizeof(float) * (n_cat * emb_dim + n_ord));
    float *h = malloc(sizeof(float) * hidden);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Build input vector
        int off = 0;
        for (int ci = 0, f = 0; f < d; f++) {
            if (ft[f]) { // categorical
                const float *e = emb + ((long)ci * 256 + xi[f]) * emb_dim;
                for (int d = 0; d < emb_dim; d++) inp[off++] = e[d];
                ci++;
            } else { // ordinal
                float v = (float)xi[f];
                float mean = ord_stats[2 * (f - ci)];
                float std  = ord_stats[2 * (f - ci) + 1];
                inp[off++] = (v - mean) / std;
            }
        }

        // Hidden layer
        for (int u = 0; u < hidden; u++) {
            float sum = b1[u];
            for (int j = 0; j < off; j++) sum += inp[j] * W1[(long)j * hidden + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < hidden; u++) sum += h[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```