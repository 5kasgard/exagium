```hypothesis
Family: label-poly2 (logistic regression with pairwise ordinal interactions).
Why: Adult has 6 ordinal features (age, fnlwgt, education-num, capital-gain, capital-loss, hours-per-week); their pairwise products (15 terms) capture key non-linearities (e.g., age×hours, capital-gain×capital-loss) that a linear model misses, while adding only ~30 multiply-adds per item (C=2). The model stays a single linear layer, so inference is still a few dot products with tiny memory.
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or Ir/item ≥ 1000.
```
```python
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
    rng = np.random.default_rng(SEED)

    d = X.shape[1]
    types = card["input"]["types"]
    ordinal_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    categorical_idx = [j for j, t in enumerate(types) if t == "categorical"]
    n_ord = len(ordinal_idx)
    n_cat = len(categorical_idx)
    n_pairs = n_ord * (n_ord - 1) // 2

    # Ordinal z-score parameters
    ord_mu = np.zeros(n_ord, np.float64)
    ord_sd = np.zeros(n_ord, np.float64)
    for i, j in enumerate(ordinal_idx):
        v = X[:, j].astype(np.float64)
        ord_mu[i] = v.mean()
        ord_sd[i] = v.std() or 1.0

    # Categorical one-hot encoders
    cat_enc = []
    cat_dims = []
    for j in categorical_idx:
        vals = np.unique(X[:, j])
        E = np.zeros((256, len(vals)), np.float32)
        E[vals, np.arange(len(vals))] = 1.0
        cat_enc.append(E)
        cat_dims.append(len(vals))

    # Build feature matrix Z: [ordinal_z (n_ord), interactions (n_pairs), categorical_onehot (sum cat_dims)]
    n = X.shape[0]
    Z_parts = []

    Z_ord = np.zeros((n, n_ord), np.float32)
    for i, j in enumerate(ordinal_idx):
        Z_ord[:, i] = (X[:, j].astype(np.float32) - ord_mu[i]) / ord_sd[i]
    Z_parts.append(Z_ord)

    if n_pairs > 0:
        Z_inter = np.zeros((n, n_pairs), np.float32)
        p = 0
        for i in range(n_ord):
            for k in range(i + 1, n_ord):
                Z_inter[:, p] = Z_ord[:, i] * Z_ord[:, k]
                p += 1
        Z_parts.append(Z_inter)

    for idx, j in enumerate(categorical_idx):
        Z_parts.append(cat_enc[idx][X[:, j]])

    Z = np.concatenate(Z_parts, axis=1).astype(np.float32)
    k = Z.shape[1]

    # Linear model (H=0)
    W1 = np.zeros((k, C), np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            g = sg(z @ W1 + b1)
            grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Split W1 into parts
    off = 0
    ord_W = W1[off:off + n_ord]
    off += n_ord
    inter_W = W1[off:off + n_pairs] if n_pairs > 0 else np.zeros((0, C), np.float32)
    off += n_pairs
    cat_W_list = []
    for dim in cat_dims:
        cat_W_list.append(W1[off:off + dim])
        off += dim

    # Categorical lookup tables: 256 x C per categorical feature
    cat_T = []
    for E, Wc in zip(cat_enc, cat_W_list):
        cat_T.append((E @ Wc).astype(np.float32))

    # Pack weights
    # Magic(4) d H C  feature_types[d bytes]  n_ord  ord_mu[n_ord] ord_sd[n_ord]  n_pairs
    # cat_T[n_cat * 256 * C]  b1[C]  ord_W[n_ord*C]  inter_W[n_pairs*C]
    out = bytearray()
    out += struct.pack("<4i", 0x504F4C32, d, 0, C)  # 'POL2'
    # Feature types: 0=ordinal, 1=categorical
    for t in types:
        out += struct.pack("<B", 0 if t == "ordinal" else 1)
    out += struct.pack("<i", n_ord)
    for i in range(n_ord):
        out += struct.pack("<2f", float(ord_mu[i]), float(ord_sd[i]))
    out += struct.pack("<i", n_pairs)
    for T in cat_T:
        out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += ord_W.astype("<f4").tobytes()
    if n_pairs > 0:
        out += inter_W.astype("<f4").tobytes()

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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }

    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x504F4C32) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (H != 0 || C < 1 || C > 256 || d < 1) { fprintf(stderr, "bad header\n"); return 3; }

    unsigned char *ptr = wb + 16;
    unsigned char *feat_type = ptr; ptr += d;
    int n_ord = *(int32_t *)ptr; ptr += 4;
    float *ord_mu = (float *)ptr; ptr += n_ord * 4;
    float *ord_sd = (float *)ptr; ptr += n_ord * 4;
    int n_pairs = *(int32_t *)ptr; ptr += 4;

    int n_cat = d - n_ord;
    float *cat_T = (float *)ptr; ptr += (long)n_cat * 256 * C * 4;
    float *b1 = (float *)ptr; ptr += C * 4;
    float *ord_W = (float *)ptr; ptr += (long)n_ord * C * 4;
    float *inter_W = n_pairs > 0 ? (float *)ptr : NULL;

    long expected = (long)ptr - (long)wb;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z_ord = malloc(sizeof(float) * n_ord);
    float *sc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        int ord_idx = 0, cat_idx = 0;
        for (int j = 0; j < d; j++) {
            if (feat_type[j] == 0) {
                float v = (float)xi[j];
                z_ord[ord_idx] = (v - ord_mu[ord_idx]) / ord_sd[ord_idx];
                ord_idx++;
            } else {
                cat_idx++;
            }
        }

        for (int c = 0; c < C; c++) sc[c] = b1[c];

        for (int o = 0; o < n_ord; o++) {
            const float *w = ord_W + (long)o * C;
            float z = z_ord[o];
            for (int c = 0; c < C; c++) sc[c] += z * w[c];
        }

        if (n_pairs > 0) {
            int p = 0;
            for (int a = 0; a < n_ord; a++) {
                for (int b = a + 1; b < n_ord; b++) {
                    float prod = z_ord[a] * z_ord[b];
                    const float *w = inter_W + (long)p * C;
                    for (int c = 0; c < C; c++) sc[c] += prod * w[c];
                    p++;
                }
            }
        }

        cat_idx = 0;
        for (int j = 0; j < d; j++) {
            if (feat_type[j] == 1) {
                const float *t = cat_T + ((long)cat_idx * 256 + xi[j]) * C;
                for (int c = 0; c < C; c++) sc[c] += t[c];
                cat_idx++;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```