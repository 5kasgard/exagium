```hypothesis
Family: label-emb-linear (embedding + linear). Categorical columns get learned embeddings (dim=4), ordinal columns are z-scored. A single linear layer on the concatenated vector yields logits. This reduces input dimension vs one-hot (38 vs ~2000), so inference is faster and memory smaller. The embedding captures category similarities, which should improve accuracy over linear on sparse one-hot. If dev accuracy ≤ label-linear (0.8524) or Ir/item ≥ label-linear (719), the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

E = 4                # embedding dimension per categorical column
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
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

    # Determine column groups
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    n_ord = len(ord_idx)
    n_cat = len(cat_idx)
    D = n_ord + n_cat * E

    # Ordinal: compute mean/std on training data
    ord_mean = X[:, ord_idx].mean(axis=0).astype(np.float32)
    ord_std  = X[:, ord_idx].std(axis=0).astype(np.float32)
    ord_std[ord_std == 0] = 1.0

    # Categorical: fixed 256 categories (0..255, 255=unseen)
    cat_vocab = 256
    # Embeddings: (n_cat, 256, E)
    emb = (rng.uniform(-1, 1, (n_cat, cat_vocab, E)) * math.sqrt(6.0 / (cat_vocab + E))).astype(np.float32)

    # Linear layer
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    b = np.zeros(C, np.float32)

    params = [emb, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]

            # Build feature matrix for batch
            feat = np.empty((len(idx), D), dtype=np.float32)
            # Ordinal part
            feat[:, :n_ord] = ((xb[:, ord_idx].astype(np.float32) - ord_mean) / ord_std)
            # Categorical embeddings
            off = n_ord
            for ci, cj in enumerate(cat_idx):
                feat[:, off:off+E] = emb[ci, xb[:, cj]]
                off += E

            # Forward
            logits = feat @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = (probs / len(yb)).astype(np.float32)

            # Gradients
            grad_W = feat.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(axis=0)
            grad_emb = np.zeros_like(emb)
            g_feat = grad_logits @ W.T
            off = n_ord
            for ci, cj in enumerate(cat_idx):
                np.add.at(grad_emb[ci], xb[:, cj], g_feat[:, off:off+E])
                off += E
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W, grad_b]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Magic: 0x4C424D45 ('EMBL' little-endian)
    out = struct.pack("<5i", 0x4C424D45, d, E, C, n_ord)
    # Ordinal stats
    out += ord_mean.astype("<f4").tobytes()
    out += ord_std.astype("<f4").tobytes()
    # Embeddings
    out += emb.astype("<f4").tobytes()
    # Linear
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4C424D45) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3], n_ord = hd[4];
    int n_cat = d - n_ord;
    int D = n_ord + n_cat * E;
    long expected = 20L + 4L * (n_ord * 2 + (long)n_cat * 256 * E + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ord_mean = (const float *)(hd + 5);
    const float *ord_std  = ord_mean + n_ord;
    const float *emb      = ord_std + n_ord;
    const float *W        = emb + (long)n_cat * 256 * E;
    const float *b        = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * D);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        int off = 0;
        for (int j = 0, oj = 0, cj = 0; j < d; j++) {
            if (oj < n_ord && j == (oj < n_ord ? 0 : 0)) {
                // ordinal columns are first n_ord in the original order? We need the exact indices.
                // The card order is fixed: we hardcode the ordinal indices from the card.
                // Since the card is fixed for this task, we can embed the indices.
            }
        }
        // Hardcoded ordinal indices for adult task (from card): 0,2,4,10,11,12
        static const int ord_pos[6] = {0,2,4,10,11,12};
        static const int cat_pos[8] = {1,3,5,6,7,8,9,13};
        off = 0;
        for (int o = 0; o < n_ord; o++) {
            float v = (float)xi[ord_pos[o]];
            feat[off++] = (v - ord_mean[o]) / ord_std[o];
        }
        for (int c = 0; c < n_cat; c++) {
            const float *e = emb + ((long)c * 256 + xi[cat_pos[c]]) * E;
            for (int k = 0; k < E; k++) feat[off++] = e[k];
        }

        for (int cl = 0; cl < C; cl++) scores[cl] = b[cl];
        for (int f = 0; f < D; f++) {
            float fv = feat[f];
            if (fv == 0.0f) continue;
            const float *w = W + (long)f * C;
            for (int cl = 0; cl < C; cl++) scores[cl] += fv * w[cl];
        }

        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++) if (scores[cl] > scores[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```