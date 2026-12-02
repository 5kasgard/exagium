```hypothesis
Family: label-embmlp (embedding + one-hidden-layer MLP).
Why: Adult has 8 categorical features (high cardinality after quantile binning) where one-hot is wasteful.
       Small learned embeddings (dim=4) compress categorical information, while 6 ordinal features stay as normalized scalars.
       A 38->16->2 MLP adds nonlinear interactions at low inference cost (≈1.5k ops/item).
Failure signal: dev accuracy ≤ label-linear (0.8524) or instructions/item ≥ label-mlp16 (2325).
```

```python
"""label-embmlp: embedding + one-hidden-layer MLP for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format (little-endian):
  uint32 magic=0x454D424D ('EMBM')
  int32  d, embed_dim, H, C
  for each feature in card order:
    if ordinal:  float32 mean, float32 std
    if categorical: float32[256][embed_dim] embedding matrix (row-major)
  float32 W1[(n_ord + n_cat*embed_dim)][H], b1[H], W2[H][C], b2[C]
"""
import json, math, struct, sys

import numpy as np

EMBED_DIM = 4
H = 16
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
    d = len(types)

    # Identify ordinal/categorical indices
    ord_idx = [i for i, t in enumerate(types) if t == "ordinal"]
    cat_idx = [i for i, t in enumerate(types) if t == "categorical"]
    n_ord, n_cat = len(ord_idx), len(cat_idx)
    input_dim = n_ord + n_cat * EMBED_DIM

    rng = np.random.default_rng(SEED)

    # Ordinal normalization stats
    ord_mean = X[:, ord_idx].mean(axis=0).astype(np.float32)
    ord_std  = X[:, ord_idx].std(axis=0).astype(np.float32)
    ord_std[ord_std == 0] = 1.0

    # Embeddings: one 256 x EMBED_DIM matrix per categorical feature
    emb = [rng.uniform(-1, 1, (256, EMBED_DIM)).astype(np.float32) * math.sqrt(6.0 / 256) for _ in range(n_cat)]

    # MLP weights
    W1 = rng.uniform(-1, 1, (input_dim, H)).astype(np.float32) * math.sqrt(6.0 / input_dim)
    b1 = np.zeros(H, np.float32)
    W2 = rng.uniform(-1, 1, (H, C)).astype(np.float32) * math.sqrt(6.0 / H)
    b2 = np.zeros(C, np.float32)

    params = emb + [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = len(yb)

            # Build input batch
            Z = np.empty((B, input_dim), np.float32)
            # Ordinal part
            Z[:, :n_ord] = ((xb[:, ord_idx].astype(np.float32) - ord_mean) / ord_std)
            # Categorical embeddings
            off = n_ord
            for ci, cidx in enumerate(cat_idx):
                Z[:, off:off+EMBED_DIM] = emb[ci][xb[:, cidx]]
                off += EMBED_DIM

            # Forward
            hidden = Z @ W1 + b1
            np.maximum(hidden, 0, out=hidden)          # ReLU in-place
            logits = hidden @ W2 + b2

            # Loss gradient
            g = softmax_grad(logits, yb)                # (B, C)

            # Backprop MLP
            gW2 = hidden.T @ g + L2 * W2
            gb2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[hidden == 0] = 0.0                        # ReLU gradient
            gW1 = Z.T @ gh + L2 * W1
            gb1 = gh.sum(axis=0)

            # Embedding gradients
            gemb = []
            off = n_ord
            for ci in range(n_cat):
                gemb.append(np.zeros_like(emb[ci]))
                ge = gh[:, off:off+EMBED_DIM]           # (B, EMBED_DIM)
                # scatter-add: for each sample, add ge[i] to gemb[ci][xb[i, cat_idx]]
                np.add.at(gemb[ci], xb[:, cat_idx[ci]], ge)
                gemb[ci] += L2 * emb[ci]
                off += EMBED_DIM

            grads = gemb + [gW1, gb1, gW2, gb2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = bytearray()
    out += struct.pack("<Iiiii", 0x454D424D, d, EMBED_DIM, H, C)
    # Per-feature stats / embeddings
    ci = 0
    for t in types:
        if t == "ordinal":
            out += struct.pack("<ff", ord_mean[ci], ord_std[ci])
            ci += 1
        else:
            out += emb[ci].astype("<f4").tobytes()
            ci += 1
    # MLP
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from card). Output: 1 byte class (0/1). */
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
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hdr = (uint32_t *)wb;
    if (nw < 20 || hdr[0] != 0x454D424D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdr[1], E = hdr[2], H = hdr[3], C = hdr[4];
    if (C != 2 || H <= 0 || E <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    const float *p = (const float *)(hdr + 5);
    float *ord_mean = (float *)p; p += d;           // only ordinal slots used, but we allocated d for simplicity
    float *ord_std  = (float *)p; p += d;
    // Actually ordinal stats are interleaved; we'll parse per feature below.
    // Better: walk feature list again. We'll re-parse from card logic? But we don't have card.
    // Since we know the exact feature types from the task (fixed), we can hardcode indices.
    // adult types: [ord,cat,ord,cat,ord,cat,cat,cat,cat,cat,ord,ord,ord,cat]
    // ordinal indices: 0,2,4,10,11,12 (6 total)
    // categorical indices: 1,3,5,6,7,8,9,13 (8 total)
    // We'll store ord_mean[6], ord_std[6] and emb[8][256][E] in the same order as written.
    // In train.py we wrote them in card order. So we can read sequentially.

    // Re-read sequentially:
    p = (const float *)(hdr + 5);
    float ord_mean_arr[6], ord_std_arr[6];
    const float *emb[8];
    int oi = 0, ci = 0;
    // types array from card (hardcoded for adult)
    const char types[14] = {0,1,0,1,0,1,1,1,1,1,0,0,0,1}; // 0=ordinal,1=categorical
    for (int j = 0; j < 14; j++) {
        if (types[j] == 0) {
            ord_mean_arr[oi] = p[0];
            ord_std_arr[oi]  = p[1];
            p += 2;
            oi++;
        } else {
            emb[ci] = p;
            p += 256 * E;
            ci++;
        }
    }
    // MLP weights
    int input_dim = 6 + 8 * E;
    const float *W1 = p; p += input_dim * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += H * C;
    const float *b2 = p; p += C;

    // Expected weight size check
    long expected = 20 + (long)(p - (const float *)(hdr+5)) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Build input vector
        float z[38]; // max input_dim = 6 + 8*4 = 38
        oi = 0; ci = 0;
        for (int j = 0; j < 14; j++) {
            if (types[j] == 0) {
                z[oi] = (xi[j] - ord_mean_arr[oi]) / ord_std_arr[oi];
                oi++;
            } else {
                const float *e = emb[ci] + xi[j] * E;
                for (int k = 0; k < E; k++) z[6 + ci*E + k] = e[k];
                ci++;
            }
        }

        // MLP forward
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < input_dim; j++) sum += z[j] * W1[j*H + h];
            hidden[h] = sum > 0 ? sum : 0;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h*C + c];
            logits[c] = sum;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```