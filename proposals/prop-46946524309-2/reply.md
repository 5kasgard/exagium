```hypothesis
Family: label-embed (embedding + shallow MLP for tabular data).
Why: Categorical columns in Adult have semantic similarities (e.g., occupations) that one-hot ignores; learned embeddings capture this in low dimensions, enabling a tiny MLP (H=16) to model interactions efficiently. Inference cost stays low: 14-byte input -> ~100 float ops + embedding lookups.
Failure signal: Dev accuracy ≤ 0.8524 (label-linear) or inference > 2× label-linear ns/item.
```

```python
"""label-embed: embeddings for categorical columns + one hidden ReLU layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights: magic 0x454D4231, d, n_cat, n_ord, E, H, C; column types (uint8);
ordinal mean/std (float32); embeddings [n_cat, 256, E] (float32);
MLP: W1[D,H], b1[H], W2[H,C], b2[C] (or linear if H=0). D = n_cat*E + n_ord."""
import json, math, struct, sys

import numpy as np

E = 8          # embedding size per categorical column
H = 16         # hidden units (0 = linear)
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

    cat_cols = [j for j, t in enumerate(types) if t == "categorical"]
    ord_cols = [j for j, t in enumerate(types) if t == "ordinal"]
    n_cat, n_ord = len(cat_cols), len(ord_cols)
    D = n_cat * E + n_ord

    rng = np.random.default_rng(SEED)

    # Ordinal normalization stats (on all train)
    ord_mean = np.zeros(n_ord, np.float32)
    ord_std = np.ones(n_ord, np.float32)
    for idx, j in enumerate(ord_cols):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std()
        ord_mean[idx] = mu
        ord_std[idx] = sd if sd > 0 else 1.0

    # Precompute normalized ordinal features
    X_ord = np.zeros((X.shape[0], n_ord), np.float32)
    for idx, j in enumerate(ord_cols):
        X_ord[:, idx] = (X[:, j].astype(np.float32) - ord_mean[idx]) / ord_std[idx]

    # Embeddings: one per categorical column, shape (256, E)
    embeddings = []
    for _ in range(n_cat):
        # uniform Xavier for embedding (fan_in=1, fan_out=E)
        bound = math.sqrt(3.0 / E)
        emb = rng.uniform(-bound, bound, (256, E)).astype(np.float32)
        embeddings.append(emb)

    # MLP weights
    if H:
        W1 = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / (D + H))).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / (H + C))).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = embeddings + [W1, b1, W2, b2]
    else:
        W1 = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / (D + C))).astype(np.float32)
        b1 = np.zeros(C, np.float32)
        params = embeddings + [W1, b1]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    idx_all = np.arange(n)

    for _ in range(epochs):
        rng.shuffle(idx_all)
        for s in range(0, n, BATCH):
            idx = idx_all[s:s + BATCH]
            B = len(idx)
            # Build input batch Z (B, D)
            Z = np.zeros((B, D), np.float32)
            off = 0
            for ci, j in enumerate(cat_cols):
                Z[:, off:off + E] = embeddings[ci][X[idx, j]]
                off += E
            for oi in range(n_ord):
                Z[:, off] = X_ord[idx, oi]
                off += 1

            # Forward
            if H:
                a = Z @ W1 + b1
                h = np.maximum(a, 0)
                logits = h @ W2 + b2
            else:
                logits = Z @ W1 + b1

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), y[idx]] -= 1.0
            grad_logits = (probs / B).astype(np.float32)

            # Backward
            grads = []
            if H:
                grad_W2 = h.T @ grad_logits + L2 * W2
                grad_b2 = grad_logits.sum(axis=0)
                grad_h = grad_logits @ W2.T
                grad_a = grad_h * (a > 0).astype(np.float32)
                grad_W1 = Z.T @ grad_a + L2 * W1
                grad_b1 = grad_a.sum(axis=0)
                grad_Z = grad_a @ W1.T
                grads = [None] * n_cat + [grad_W1, grad_b1, grad_W2, grad_b2]
            else:
                grad_W1 = Z.T @ grad_logits + L2 * W1
                grad_b1 = grad_logits.sum(axis=0)
                grad_Z = grad_logits @ W1.T
                grads = [None] * n_cat + [grad_W1, grad_b1]

            # Embedding gradients
            off = 0
            for ci in range(n_cat):
                grad_emb = np.zeros_like(embeddings[ci])
                cols = X[idx, cat_cols[ci]]
                np.add.at(grad_emb, cols, grad_Z[:, off:off + E])
                grads[ci] = grad_emb
                off += E

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x454D4231  # 'EMB1'
    col_types = bytearray(1 if t == "categorical" else 0 for t in types)
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<I", magic))
        f.write(struct.pack("<6i", d, n_cat, n_ord, E, H, C))
        f.write(col_types)
        f.write(ord_mean.astype("<f4").tobytes())
        f.write(ord_std.astype("<f4").tobytes())
        for emb in embeddings:
            f.write(emb.astype("<f4").tobytes())
        if H:
            f.write(W1.astype("<f4").tobytes())
            f.write(b1.astype("<f4").tobytes())
            f.write(W2.astype("<f4").tobytes())
            f.write(b2.astype("<f4").tobytes())
        else:
            f.write(W1.astype("<f4").tobytes())
            f.write(b1.astype("<f4").tobytes())


if __name__ == "__main__":
    main()
```

```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index. */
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

    const uint32_t *hdr = (const uint32_t *)wb;
    if (nw < 4 || hdr[0] != 0x454D4231) { fprintf(stderr, "bad magic\n"); return 3; }
    const int32_t *hd = (const int32_t *)(wb + 4);
    int d = hd[0], n_cat = hd[1], n_ord = hd[2], E = hd[3], H = hd[4], C = hd[5];
    if (C < 1 || C > 256 || d != 14) { fprintf(stderr, "bad header dims\n"); return 3; }

    const uint8_t *col_types = wb + 4 + 24;
    const float *ord_mean = (const float *)(col_types + d);
    const float *ord_std = ord_mean + n_ord;
    const float *emb_base = ord_std + n_ord;

    // Compute expected weight size
    long emb_floats = (long)n_cat * 256 * E;
    long D = (long)n_cat * E + n_ord;
    long mlp_floats = H ? (D * H + H + H * C + C) : (D * C + C);
    long expected = 4 + 24 + d + (n_ord + n_ord + emb_floats + mlp_floats) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    // Pointers to embeddings per categorical column
    const float **emb = malloc(n_cat * sizeof(float *));
    const float *p = emb_base;
    for (int i = 0; i < n_cat; i++) {
        emb[i] = p;
        p += 256 * E;
    }

    // MLP weights
    const float *W1 = p; p += D * (H ? H : C);
    const float *b1 = p; p += H ? H : C;
    const float *W2 = H ? p : NULL; if (H) p += H * C;
    const float *b2 = H ? p : NULL;

    float *Z = malloc(D * sizeof(float));
    float *hidden = H ? malloc(H * sizeof(float)) : NULL;
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Build Z
        int off = 0;
        for (int j = 0, ci = 0, oi = 0; j < d; j++) {
            if (col_types[j]) { // categorical
                const float *e = emb[ci] + xi[j] * E;
                for (int u = 0; u < E; u++) Z[off++] = e[u];
                ci++;
            } else { // ordinal
                Z[off++] = (xi[j] - ord_mean[oi]) / ord_std[oi];
                oi++;
            }
        }

        // Forward
        if (H) {
            for (int u = 0; u < H; u++) {
                float sum = b1[u];
                for (int v = 0; v < D; v++) sum += Z[v] * W1[v * H + u];
                hidden[u] = sum > 0 ? sum : 0;
            }
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int u = 0; u < H; u++) sum += hidden[u] * W2[u * C + c];
                logits[c] = sum;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int v = 0; v < D; v++) sum += Z[v] * W1[v * C + c];
                logits[c] = sum;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```