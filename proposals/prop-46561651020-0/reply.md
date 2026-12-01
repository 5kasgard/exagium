```hypothesis
Family: label-poly2 – linear model augmented with pairwise products of ordinal features.
Why: Adult has 6 ordinal features (age, fnlwgt, education-num, capital-gain, capital-loss, hours-per-week); their 15 pairwise interactions capture nonlinearities (e.g., age×hours) that a pure linear model misses. Inference adds only 15 multiplications and 15×C multiply-adds per item (~1.5× label-linear cost). If dev accuracy ≤ label-linear (0.8524), the interactions do not help for this task.
```

```python
"""label-poly2: linear model with pairwise ordinal interactions.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x504F4C32, d, C, n_ord, d×int32 type (0=ord,1=cat),
then per feature: ordinal→256 z-table + C weights; cat→256×C weights,
then C bias, then n_pairs×C interaction weights (n_pairs=n_ord*(n_ord-1)/2)."""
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
    d = card["input"]["bytes"]
    C = card["classes"]
    types = card["input"]["types"]

    rng = np.random.default_rng(SEED)

    # Build design matrix Z and track ordinal feature columns
    Z_cols = []
    ord_col_idx = []          # column index in Z for each ordinal feature (by feature order)
    cat_tables = []           # for each cat feature: (seen_vals, col_indices)
    ord_params = []           # for each ord feature: (mu, sd)

    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            ord_params.append((mu, sd))
            z = (v - mu) / sd
            Z_cols.append(z[:, None])
            ord_col_idx.append(len(Z_cols) - 1)
        else:
            vals = np.unique(v[v != 255])           # 255 = unseen
            E = np.zeros((len(v), len(vals)), np.float32)
            for idx, val in enumerate(vals):
                E[v == val, idx] = 1.0
            Z_cols.append(E)
            cat_tables.append((vals, list(range(len(Z_cols) - 1, len(Z_cols) - 1 + len(vals)))))

    Z = np.concatenate(Z_cols, axis=1).astype(np.float32)
    n, k = Z.shape

    # Add pairwise interactions of ordinal features
    n_ord = len(ord_col_idx)
    pair_list = []
    inter_cols = []
    for i in range(n_ord):
        for j in range(i + 1, n_ord):
            pair_list.append((ord_col_idx[i], ord_col_idx[j]))
            inter_cols.append(Z[:, ord_col_idx[i]] * Z[:, ord_col_idx[j]])
    n_pairs = len(pair_list)
    if n_pairs:
        Z_inter = np.column_stack(inter_cols).astype(np.float32)
        Z = np.concatenate([Z, Z_inter], axis=1)

    k = Z.shape[1]
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Extract weights for export
    # Ordinal features: z-table (256) and weight vector (C)
    z_tables = []
    w_vecs = []
    for j, (mu, sd) in enumerate(ord_params):
        z_table = (np.arange(256, dtype=np.float32) - mu) / sd
        z_tables.append(z_table)
        w_vecs.append(W[ord_col_idx[j], :].astype(np.float32))

    # Categorical features: 256×C weight table (unseen=0)
    w_tables = []
    for (vals, col_idxs), _ in zip(cat_tables, range(len(cat_tables))):
        table = np.zeros((256, C), np.float32)
        for val, cidx in zip(vals, col_idxs):
            table[val] = W[cidx, :]
        w_tables.append(table.astype(np.float32))

    # Interaction weights
    inter_weights = np.zeros((n_pairs, C), np.float32)
    for p, (c1, c2) in enumerate(pair_list):
        inter_weights[p] = W[k - n_pairs + p, :]

    # Write weights.bin
    type_codes = np.array([0 if t == "ordinal" else 1 for t in types], dtype=np.int32)
    n_ord = int(type_codes.sum() == 0 and 0 or (type_codes == 0).sum())  # number of ordinals
    # header: magic, d, C, n_ord, then d int32 type codes
    header = struct.pack("<4i", 0x504F4C32, d, C, n_ord)
    header += struct.pack(f"<{d}i", *type_codes.tolist())
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        # per feature
        ord_ptr = 0
        cat_ptr = 0
        for j in range(d):
            if type_codes[j] == 0:
                f.write(z_tables[ord_ptr].tobytes())
                f.write(w_vecs[ord_ptr].tobytes())
                ord_ptr += 1
            else:
                f.write(w_tables[cat_ptr].tobytes())
                cat_ptr += 1
        f.write(b.astype("<f4").tobytes())
        f.write(inter_weights.astype("<f4").tobytes())


if __name__ == "__main__":
    main()
```

```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte class (argmax).
 * Weights format: magic 0x504F4C32, d, C, n_ord, d×int32 type (0=ord,1=cat),
 * then per feature: ord→256 float z-table + C float weights; cat→256×C float weights,
 * then C float bias, then n_pairs×C float interaction weights. */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t*)wbuf;
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], n_ord = hd[3];
    if (d < 1 || C < 1 || C > 256 || n_ord < 0 || n_ord > d || nw < 16 + 4L*d) { fprintf(stderr, "bad header\n"); return 3; }
    int32_t *type_codes = hd + 4;
    float *fp = (float*)(type_codes + d);
    long header_bytes = 16 + 4L*d;
    long expected_floats = 0;
    for (int j = 0; j < d; j++) {
        if (type_codes[j] == 0) expected_floats += 256 + C;
        else expected_floats += 256 * C;
    }
    int n_pairs = n_ord * (n_ord - 1) / 2;
    expected_floats += C + n_pairs * C;
    if (nw != header_bytes + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    // Pointers into weight arrays
    float **z_table = malloc(d * sizeof(float*));
    float **w_vec  = malloc(d * sizeof(float*));
    float **w_table = malloc(d * sizeof(float*));
    for (int j = 0; j < d; j++) {
        if (type_codes[j] == 0) {
            z_table[j] = fp; fp += 256;
            w_vec[j]   = fp; fp += C;
        } else {
            w_table[j] = fp; fp += 256 * C;
        }
    }
    float *bias = fp; fp += C;
    float *inter_w = fp; fp += n_pairs * C;

    // Build ordinal index map and pair list
    int *ord_idx = malloc(n_ord * sizeof(int));
    int o = 0;
    for (int j = 0; j < d; j++) if (type_codes[j] == 0) ord_idx[o++] = j;
    int *pair_i = malloc(n_pairs * sizeof(int));
    int *pair_k = malloc(n_pairs * sizeof(int));
    int p = 0;
    for (int i = 0; i < n_ord; i++)
        for (int k = i+1; k < n_ord; k++) {
            pair_i[p] = i;
            pair_k[p] = k;
            p++;
        }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(C * sizeof(float));
    float *ord_z = malloc(n_ord * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(scores, bias, C * sizeof(float));
        int oi = 0;
        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            if (type_codes[j] == 0) {
                float z = z_table[j][val];
                for (int c = 0; c < C; c++) scores[c] += z * w_vec[j][c];
                ord_z[oi++] = z;
            } else {
                const float *w = w_table[j] + val * C;
                for (int c = 0; c < C; c++) scores[c] += w[c];
            }
        }
        for (p = 0; p < n_pairs; p++) {
            float prod = ord_z[pair_i[p]] * ord_z[pair_k[p]];
            const float *iw = inter_w + p * C;
            for (int c = 0; c < C; c++) scores[c] += prod * iw[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```