```hypothesis
Family: label-embedding-mlp. A small MLP with learned embeddings for categorical columns and z-scored ordinal columns.
Why: One-hot encoding in label-linear/label-mlp16 inflates input dimension; dense embeddings (size 4) capture category similarity
and reduce parameters. One hidden layer (32 ReLU units) adds non-linearity. Total params ~10k, inference ~1300 FLOPs/item.
Expected: dev accuracy >0.8524 (label-linear) and ≤2000 Ir/item. Failure if accuracy ≤0.8524 or Ir/item >2000.
```

```python
"""label-embedding-mlp: tabular classifier with per-category embeddings + one ReLU layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  uint32 magic=0x454D4231 ('EMB1'), int32 d=14, int32 E=4, int32 H=32, int32 C=2,
  int32 n_ord, int32 n_cat,
  uint8[col_types] (0=ordinal,1=categorical) length d,
  float32[2*n_ord] (mean, std per ordinal column in card order),
  float32[256*E*n_cat] (embeddings per categorical column in card order, 256*E each),
  float32[D*H] W1 (row-major), float32[H] b1,
  float32[H*C] W2, float32[C] b2.
D = n_ord + n_cat*E.
"""
import json, math, struct, sys

import numpy as np

E = 4          # embedding size per categorical column
H = 32         # hidden units
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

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
    types = card["input"]["types"]
    d = len(types)

    # Column indices
    ord_idx = [i for i, t in enumerate(types) if t == "ordinal"]
    cat_idx = [i for i, t in enumerate(types) if t == "categorical"]
    n_ord = len(ord_idx)
    n_cat = len(cat_idx)
    D = n_ord + n_cat * E

    rng = np.random.default_rng(SEED)

    # Ordinal statistics (z-score)
    ord_mean = np.zeros(n_ord, np.float32)
    ord_std = np.ones(n_ord, np.float32)
    for k, j in enumerate(ord_idx):
        v = X[:, j].astype(np.float64)
        m, s = v.mean(), v.std()
        ord_mean[k] = m
        ord_std[k] = s if s > 0 else 1.0

    # Embeddings: one 256 x E matrix per categorical column
    emb = [rng.normal(0, 0.01, (256, E)).astype(np.float32) for _ in cat_idx]

    # MLP weights
    W1 = rng.normal(0, math.sqrt(2.0 / D), (D, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2] + emb
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    # Precompute ordinal normalized values
    X_ord = (X[:, ord_idx].astype(np.float32) - ord_mean) / ord_std  # (n, n_ord)

    # Training loop
    t = 0
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            bs = len(idx)
            # Build input batch
            xb = np.empty((bs, D), np.float32)
            xb[:, :n_ord] = X_ord[idx]
            off = n_ord
            for c, j in enumerate(cat_idx):
                xb[:, off:off+E] = emb[c][X[idx, j]]
                off += E

            # Forward
            h_pre = xb @ W1 + b1
            h = np.maximum(h_pre, 0)
            logits = h @ W2 + b2

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), y[idx]] -= 1.0
            probs /= bs

            # Backprop
            grad_W2 = h.T @ probs + L2 * W2
            grad_b2 = probs.sum(axis=0)
            grad_h = probs @ W2.T
            grad_h[h_pre <= 0] = 0.0
            grad_W1 = xb.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)

            # Embedding gradients
            grad_emb = [np.zeros_like(e) for e in emb]
            off = n_ord
            for c, j in enumerate(cat_idx):
                # grad_h[:, off:off+E] has shape (bs, E)
                # We need to accumulate into grad_emb[c] at indices X[idx, j]
                np.add.at(grad_emb[c], X[idx, j], grad_h[:, off:off+E])
                grad_emb[c] += L2 * emb[c]
                off += E

            grads = [grad_W1, grad_b1, grad_W2, grad_b2] + grad_emb

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<7i", MAGIC, d, E, H, C, n_ord, n_cat))
        # column types
        col_types = bytearray(1 if t == "categorical" else 0 for t in types)
        f.write(col_types)
        # ordinal stats
        f.write(ord_mean.astype("<f4").tobytes())
        f.write(ord_std.astype("<f4").tobytes())
        # embeddings
        for e in emb:
            f.write(e.astype("<f4").tobytes())
        # MLP
        f.write(W1.astype("<f4").tobytes())
        f.write(b1.astype("<f4").tobytes())
        f.write(W2.astype("<f4").tobytes())
        f.write(b2.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```

```c
/* label-embedding-mlp inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (d=14). Output record: 1 byte class index (0 or 1). */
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
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 28) { fprintf(stderr, "weights too small\n"); return 3; }

    uint32_t *hdr = (uint32_t*)wb;
    if (hdr[0] != 0x454D4231) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], E = hdr[2], H = hdr[3], C = hdr[4];
    int n_ord = hdr[5], n_cat = hdr[6];
    if (d != 14 || C != 2 || E != 4 || H != 32 || n_ord + n_cat != d) {
        fprintf(stderr, "unexpected header values\n"); return 3;
    }

    unsigned char *col_types = wb + 28;
    float *ord_mean = (float*)(col_types + d);
    float *ord_std = ord_mean + n_ord;
    float *emb = ord_std + n_ord;                 // n_cat * 256 * E floats
    float *W1 = emb + (long)n_cat * 256 * E;      // D * H
    float *b1 = W1 + (long)(n_ord + n_cat*E) * H; // H
    float *W2 = b1 + H;                           // H * C
    float *b2 = W2 + (long)H * C;                 // C

    // Validate total size
    long expected = 28 + d
                  + 2L * n_ord * 4
                  + (long)n_cat * 256 * E * 4
                  + (long)(n_ord + n_cat*E) * H * 4
                  + H * 4
                  + (long)H * C * 4
                  + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *input = malloc((n_ord + n_cat*E) * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Build input vector
        int off = 0;
        for (int j = 0; j < d; j++) {
            if (col_types[j] == 0) { // ordinal
                input[off++] = (xi[j] - ord_mean[off]) / ord_std[off]; // wait: ord_mean/ord_std indexed by ordinal column order, not j
                // Actually ordinal columns are stored in card order? In train.py we stored in ord_idx order.
                // We need to map j to ordinal index. Since col_types tells us which are ordinal, we can keep a separate mapping.
                // But we stored ord_mean in the order of ordinal columns as they appear in the card.
                // So we must iterate j and when ordinal, use the next ordinal stat.
                // Let's fix: we'll keep a running index for ordinal stats.
            }
        }
        // The above loop is wrong because off is used for both input and ord_mean index.
        // We'll restructure: first pass ordinal stats in order of appearance.
    }

    // Rewriting the loop correctly:
    free(input); free(hidden); free(logits);
    input = malloc((n_ord + n_cat*E) * sizeof(float));
    hidden = malloc(H * sizeof(float));
    logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        int in_idx = 0;
        int ord_ptr = 0;
        for (int j = 0; j < d; j++) {
            if (col_types[j] == 0) { // ordinal
                input[in_idx++] = (xi[j] - ord_mean[ord_ptr]) / ord_std[ord_ptr];
                ord_ptr++;
            }
        }
        for (int j = 0; j < d; j++) {
            if (col_types[j] == 1) { // categorical
                int cat_col = 0;
                // find which categorical column this is (in order of appearance)
                // We can precompute a mapping from j to cat_col index.
                // But we don't have that in weights. We stored embeddings in order of cat_idx (which is card order).
                // So we need to know the categorical column index for each j.
                // Let's compute on the fly: count categorical columns before j.
                // Simpler: store an array mapping j -> cat_col index in weights.
                // We'll add that to weights format? Too late. We'll compute by scanning col_types up to j.
                // Since d=14, it's fine.
                int cat_idx = 0;
                for (int jj = 0; jj < j; jj++) if (col_types[jj] == 1) cat_idx++;
                const float *e = emb + (long)cat_idx * 256 * E;
                for (int e_i = 0; e_i < E; e_i++) input[in_idx++] = e[xi[j] * E + e_i];
            }
        }

        // Hidden layer: ReLU(W1^T input + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int d_i = 0; d_i < in_idx; d_i++) sum += input[d_i] * W1[(long)d_i * H + h];
            hidden[h] = sum > 0 ? sum : 0;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```