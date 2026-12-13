```hypothesis
Family: ordinal-interaction linear model (label-ordint). Adds all pairwise products of the 6 ordinal
(quantile-binned) features to a linear logistic regression. Adult income has known ordinal interactions
(e.g., age×hours-per-week, capital-gain×capital-loss) that a linear model misses. The 15 extra features
cost ~2× label-linear's CPU (still <2k Ir/item) and should lift accuracy above 0.8524. If dev accuracy
≤0.8524 or Ir/item >3000, the hypothesis fails.
```
```python
"""Ordinal-interaction linear model for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Encodes ordinal as z-score, categorical as one-hot over training values.
Adds all pairwise products of ordinal features.
Trains logistic regression with Adam (same hyperparams as label-linear).
Exports: magic, d, C, n_ord, ord_idx[], mu[], sd[], cat_ncats[], cat_start[], W_lin[K][C], b[C], W_inter[n_inter][C]."""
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
    d = card["input"]["bytes"]
    types = card["input"]["types"]

    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    n_ord = len(ord_idx)
    n_cat = len(cat_idx)

    rng = np.random.default_rng(SEED)

    # Ordinal: z-score
    mu = np.zeros(n_ord, np.float64)
    sd = np.zeros(n_ord, np.float64)
    Z_ord = np.zeros((X.shape[0], n_ord), np.float64)
    for i, j in enumerate(ord_idx):
        v = X[:, j].astype(np.float64)
        mu[i] = v.mean()
        sd[i] = v.std() or 1.0
        Z_ord[:, i] = (v - mu[i]) / sd[i]

    # Categorical: one-hot over training values
    cat_sizes = []
    cat_maps = []
    cat_starts = []
    K_cat = 0
    for j in cat_idx:
        vals = np.unique(X[:, j])
        mp = {v: idx for idx, v in enumerate(vals)}
        cat_maps.append(mp)
        cat_sizes.append(len(vals))
        cat_starts.append(K_cat)
        K_cat += len(vals)

    Z_cat = np.zeros((X.shape[0], K_cat), np.float64)
    for i, j in enumerate(cat_idx):
        mp = cat_maps[i]
        start = cat_starts[i]
        for row, v in enumerate(X[:, j]):
            if v in mp:
                Z_cat[row, start + mp[v]] = 1.0

    # Interactions: pairwise products of ordinal features
    n_inter = n_ord * (n_ord - 1) // 2
    Z_inter = np.zeros((X.shape[0], n_inter), np.float64)
    col = 0
    for i in range(n_ord):
        for j in range(i + 1, n_ord):
            Z_inter[:, col] = Z_ord[:, i] * Z_ord[:, j]
            col += 1

    # Combine
    Z = np.concatenate([Z_ord, Z_cat, Z_inter], axis=1).astype(np.float32)
    n, K = Z.shape
    K_lin = n_ord + K_cat

    # Initialize
    W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Train
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)

            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export
    magic = 0x494E5446  # "INTF"
    cat_ncats = np.zeros(d, np.int32)
    cat_start = np.zeros(d, np.int32)
    for idx, j in enumerate(cat_idx):
        cat_ncats[j] = cat_sizes[idx]
        cat_start[j] = n_ord + cat_starts[idx]

    W_lin = W[:K_lin].astype('<f4').ravel()
    b_flat = b.astype('<f4')
    W_inter = W[K_lin:].astype('<f4').ravel()

    out = struct.pack('<4i', magic, d, C, n_ord)
    out += np.array(ord_idx, dtype='<i4').tobytes()
    out += mu.astype('<f4').tobytes()
    out += sd.astype('<f4').tobytes()
    out += cat_ncats.astype('<i4').tobytes()
    out += cat_start.astype('<i4').tobytes()
    out += W_lin.tobytes()
    out += b_flat.tobytes()
    out += W_inter.tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Ordinal-interaction linear model: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte class index.
 * Weights format: magic(0x494E5446), d, C, n_ord, ord_idx[n_ord], mu[n_ord], sd[n_ord],
 *   cat_ncats[d], cat_start[d], W_lin[K][C], b[C], W_inter[n_inter][C] (all little-endian).
 * K = n_ord + sum(cat_ncats). n_inter = n_ord*(n_ord-1)/2. */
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

    uint32_t *u32 = (uint32_t *)wb;
    if (nw < 16 || u32[0] != 0x494E5446) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int)u32[1];
    int C = (int)u32[2];
    int n_ord = (int)u32[3];
    if (C < 1 || C > 256 || n_ord < 0 || n_ord > d) { fprintf(stderr, "bad header\n"); return 3; }

    int n_inter = n_ord * (n_ord - 1) / 2;
    uint32_t *p = u32 + 4;
    if ((char*)(p + n_ord) > (char*)wb + nw) { fprintf(stderr, "truncated ord_idx\n"); return 3; }
    int32_t *ord_idx = (int32_t *)p; p += n_ord;
    float *mu = (float *)p; p += n_ord;
    float *sd = (float *)p; p += n_ord;
    int32_t *cat_ncats = (int32_t *)p; p += d;
    int32_t *cat_start = (int32_t *)p; p += d;

    long K = n_ord;
    for (int j = 0; j < d; j++) K += cat_ncats[j];
    float *W_lin = (float *)p; p += K * C;
    float *b = (float *)p; p += C;
    float *W_inter = (float *)p; p += n_inter * C;

    if ((char*)p != (char*)wb + nw) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *acc = malloc(sizeof(float) * C);
    float *z_ord = malloc(sizeof(float) * n_ord);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) acc[c] = b[c];

        for (int o = 0; o < n_ord; o++) {
            int j = ord_idx[o];
            uint8_t v = xi[j];
            float z = (v - mu[o]) / sd[o];
            z_ord[o] = z;
            float *w = W_lin + o * C;
            for (int c = 0; c < C; c++) acc[c] += z * w[c];
        }

        for (int j = 0; j < d; j++) {
            int nc = cat_ncats[j];
            if (nc == 0) continue;
            uint8_t v = xi[j];
            if (v < nc) {
                int idx = cat_start[j] + v;
                float *w = W_lin + idx * C;
                for (int c = 0; c < C; c++) acc[c] += w[c];
            }
        }

        int pair = 0;
        for (int i1 = 0; i1 < n_ord; i1++) {
            for (int i2 = i1 + 1; i2 < n_ord; i2++) {
                float prod = z_ord[i1] * z_ord[i2];
                float *w = W_inter + pair * C;
                for (int c = 0; c < C; c++) acc[c] += prod * w[c];
                pair++;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```