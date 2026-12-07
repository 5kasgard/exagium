```hypothesis
Family: label-poly2 (logistic regression on degree-2 polynomial features).
Why: Optdigits pixels have strong spatial interactions (strokes, loops). A linear model misses pairwise products (e.g., two adjacent pixels both high). Adding all pairwise products of z-scored ordinal features captures these interactions without deep nonlinearities. The model remains a single linear layer on expanded features, so inference is a few thousand multiply-adds (still far below label-gbdt). We fix hyperparameters (Adam, L2=1e-4) and train on all data.
Failure signal: Dev accuracy ≤ label-linear (0.9613) would show pairwise terms don't help or overfit given 2867 samples.
```

```python
"""label-poly2: logistic regression on degree-2 polynomial features (pairwise products of z-scored ordinal bytes).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x504F4C32, d_ord, d_cat, C, num_pairs, total_cat_vals
  float32 z_table[d_ord][256]          # z-scored value for each byte
  for each cat feature:
    int32 nvals, uint8 values[nvals], uint8 map[256]  # map[byte]=index or 255
  float32 W_lin_ord[d_ord][C]
  float32 W_pair[num_pairs][C]
  float32 W_cat[total_cat_vals][C]
  float32 bias[C]
"""
import json, math, struct, sys

import numpy as np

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
    d = X.shape[1]

    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_idx = [j for j, t in enumerate(types) if t != "ordinal"]
    d_ord, d_cat = len(ord_idx), len(cat_idx)

    rng = np.random.default_rng(SEED)

    # Build z-table for ordinal features
    z_table = np.zeros((d_ord, 256), dtype=np.float32)
    X_ord = X[:, ord_idx].astype(np.float32)
    for i, j in enumerate(ord_idx):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        z_table[i] = ((np.arange(256) - mu) / sd).astype(np.float32)
    Z_ord = z_table[X_ord.astype(np.int32)]  # (n, d_ord)

    # Pairwise products (including squares)
    num_pairs = d_ord * (d_ord + 1) // 2
    Z_pair = np.empty((X.shape[0], num_pairs), dtype=np.float32)
    col = 0
    for i in range(d_ord):
        for k in range(i, d_ord):
            Z_pair[:, col] = Z_ord[:, i] * Z_ord[:, k]
            col += 1

    # Categorical: one-hot per feature, concatenated
    cat_maps = []      # list of (nvals, values, map256)
    cat_weights = []   # list of one-hot columns per feature
    total_cat_vals = 0
    for j in cat_idx:
        vals = np.unique(X[:, j])
        nvals = len(vals)
        mp = np.full(256, 255, dtype=np.uint8)
        mp[vals] = np.arange(nvals, dtype=np.uint8)
        cat_maps.append((nvals, vals.astype(np.uint8), mp))
        total_cat_vals += nvals
    Z_cat = np.empty((X.shape[0], total_cat_vals), dtype=np.float32)
    col = 0
    for i, j in enumerate(cat_idx):
        nvals, vals, mp = cat_maps[i]
        idx = mp[X[:, j].astype(np.int32)]
        Z_cat[np.arange(X.shape[0]), col + idx] = 1.0
        col += nvals

    # Full expanded design matrix
    Z = np.concatenate([Z_ord, Z_pair, Z_cat], axis=1).astype(np.float32)
    n, k = Z.shape

    # Logistic regression with Adam
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            gW = z.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            t += 1
            mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            lr_t = LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            W -= lr_t
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)

    # Split weights
    W_lin_ord = W[:d_ord]
    W_pair = W[d_ord:d_ord + num_pairs]
    W_cat = W[d_ord + num_pairs:]

    # Write weights.bin
    out = bytearray()
    out += struct.pack("<6i", 0x504F4C32, d_ord, d_cat, C, num_pairs, total_cat_vals)
    out += z_table.astype("<f4").tobytes()
    for nvals, vals, mp in cat_maps:
        out += struct.pack("<i", nvals)
        out += vals.tobytes()
        out += mp.tobytes()
    out += W_lin_ord.astype("<f4").tobytes()
    out += W_pair.astype("<f4").tobytes()
    out += W_cat.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (ordinal pixels). Output: 1 byte class.
 * Weights format matches train.py. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hdr = (int32_t *)wb;
    if (nw < 24 || hdr[0] != 0x504F4C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d_ord = hdr[1], d_cat = hdr[2], C = hdr[3], num_pairs = hdr[4], total_cat_vals = hdr[5];
    if (C < 1 || C > 256) { fprintf(stderr, "bad class count\n"); return 3; }

    unsigned char *p = wb + 24;
    float *z_table = (float *)p; p += d_ord * 256 * sizeof(float);

    int *cat_nvals = malloc(d_cat * sizeof(int));
    unsigned char **cat_vals = malloc(d_cat * sizeof(unsigned char *));
    unsigned char **cat_map = malloc(d_cat * sizeof(unsigned char *));
    for (int i = 0; i < d_cat; i++) {
        cat_nvals[i] = *(int32_t *)p; p += 4;
        cat_vals[i] = p; p += cat_nvals[i];
        cat_map[i] = p; p += 256;
    }

    float *W_lin_ord = (float *)p; p += d_ord * C * sizeof(float);
    float *W_pair = (float *)p; p += num_pairs * C * sizeof(float);
    float *W_cat = (float *)p; p += total_cat_vals * C * sizeof(float);
    float *bias = (float *)p; p += C * sizeof(float);

    if (p - wb != nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(C * sizeof(float));
    float *z = malloc(d_ord * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d_ord + d_cat) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d_ord + d_cat); return 3; }

        // ordinal z-scores
        for (int j = 0; j < d_ord; j++) z[j] = z_table[j * 256 + xi[j]];

        // init scores with bias
        for (int c = 0; c < C; c++) scores[c] = bias[c];

        // linear ordinal
        for (int j = 0; j < d_ord; j++) {
            float zj = z[j];
            float *w = W_lin_ord + j * C;
            for (int c = 0; c < C; c++) scores[c] += zj * w[c];
        }

        // pairwise products
        int pair_idx = 0;
        for (int j = 0; j < d_ord; j++) {
            float zj = z[j];
            for (int k2 = j; k2 < d_ord; k2++) {
                float zk = z[k2];
                float *w = W_pair + pair_idx * C;
                for (int c = 0; c < C; c++) scores[c] += zj * zk * w[c];
                pair_idx++;
            }
        }

        // categorical
        int cat_offset = 0;
        for (int i = 0; i < d_cat; i++) {
            unsigned char v = xi[d_ord + i];
            unsigned char idx = cat_map[i][v];
            if (idx != 255) {
                float *w = W_cat + (cat_offset + idx) * C;
                for (int c = 0; c < C; c++) scores[c] += w[c];
            }
            cat_offset += cat_nvals[i];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```