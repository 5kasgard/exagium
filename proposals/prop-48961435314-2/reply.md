```hypothesis
Family: label-poly2 – a linear model augmented with all pairwise products of the 6 ordinal features.
Why it should work: The Adult dataset has 6 ordinal columns (age, fnlwgt, education-num, capital-gain, capital-loss, hours-per-week). Their interactions (e.g., age × hours-per-week) can capture non-linearities that a pure linear model misses, while adding only 15 extra features. Inference stays extremely fast: 15 multiplies and 30 multiply-adds per example, keeping cost near label-linear.
Failure mode: If the interactions add noise or overfit the tuning split, dev accuracy will not beat label-linear (0.8524).
```
```python
"""label-poly2: linear model with pairwise ordinal interactions.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format (little-endian):
  magic(4) = 0x504F4C32 ("POL2")
  d, C, n_ord, D_lin, P = 5 int32
  ord_idx[n_ord] int32
  T[d][256][C] float32
  b[C] float32
  Z_ord[n_ord][256] float32   (z-scored ordinal values)
  W_inter[P][C] float32       (interaction weights)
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
    d = card["input"]["bytes"]
    types = card["input"]["types"]

    # Identify ordinal features
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    n_ord = len(ord_idx)
    P = n_ord * (n_ord - 1) // 2

    rng = np.random.default_rng(SEED)

    # Build encoding for linear part (same as label-linear)
    enc = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)

    # Linear design matrix
    Z_lin = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, D_lin = Z_lin.shape

    # Ordinal z-scored values (for interactions)
    Z_ord_vals = np.zeros((n, n_ord), dtype=np.float32)
    for k, j in enumerate(ord_idx):
        E = enc[j]  # 256 x 1
        Z_ord_vals[:, k] = E[X[:, j], 0]

    # Interaction features
    Z_inter = np.zeros((n, P), dtype=np.float32)
    p = 0
    for i in range(n_ord):
        for j in range(i + 1, n_ord):
            Z_inter[:, p] = Z_ord_vals[:, i] * Z_ord_vals[:, j]
            p += 1

    # Full design matrix
    Z = np.concatenate([Z_lin, Z_inter], axis=1)
    D = Z.shape[1]

    # Initialize weights
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P_ = np.exp(S)
            P_ /= P_.sum(axis=1, keepdims=True)
            P_[np.arange(len(yy)), yy] -= 1.0
            g = (P_ / len(yy)).astype(np.float32)
            # Gradients
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Split weights
    W_lin = W[:D_lin]
    W_inter = W[D_lin:]

    # Build T tables for linear part (d x 256 x C)
    T = np.zeros((d, 256, C), dtype=np.float32)
    off = 0
    for j, E in enumerate(enc):
        dim = E.shape[1]
        T[j] = (E.astype(np.float32) @ W_lin[off:off + dim]).astype(np.float32)
        off += dim

    # Build Z_ord table (n_ord x 256) – the z-scored values for each ordinal feature
    Z_ord_table = np.zeros((n_ord, 256), dtype=np.float32)
    for k, j in enumerate(ord_idx):
        Z_ord_table[k] = enc[j][:, 0].astype(np.float32)

    # Pack weights
    magic = 0x504F4C32
    header = struct.pack("<5i", magic, d, C, n_ord, D_lin)
    header += struct.pack(f"<{n_ord}i", *ord_idx)
    out = header
    out += T.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += Z_ord_table.astype("<f4").tobytes()
    out += W_inter.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index.
 * Weights layout (little-endian):
 *   magic(4)=0x504F4C32, d, C, n_ord, D_lin
 *   ord_idx[n_ord] (int32)
 *   T[d][256][C] float32
 *   b[C] float32
 *   Z_ord[n_ord][256] float32
 *   W_inter[P][C] float32  where P = n_ord*(n_ord-1)/2
 */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], n_ord = hd[3], D_lin = hd[4];
    int32_t *ord_idx = hd + 5;
    int P = n_ord * (n_ord - 1) / 2;
    long expected = 20L + 4L * n_ord + 4L * ((long)d * 256 * C + C + (long)n_ord * 256 + (long)P * C);
    if (C < 1 || C > 256 || nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(ord_idx + n_ord);
    const float *b = T + (long)d * 256 * C;
    const float *Z_ord = b + C;
    const float *W_inter = Z_ord + (long)n_ord * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    float *ord_vals = malloc(sizeof(float) * n_ord);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part: acc = b + sum_j T[j, xi[j], :]
        for (int c = 0; c < C; c++) acc[c] = b[c];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }

        // Ordinal z-scored values
        for (int o = 0; o < n_ord; o++) {
            ord_vals[o] = Z_ord[o * 256 + xi[ord_idx[o]]];
        }

        // Pairwise interactions
        const float *wptr = W_inter;
        for (int i1 = 0; i1 < n_ord; i1++) {
            for (int i2 = i1 + 1; i2 < n_ord; i2++) {
                float prod = ord_vals[i1] * ord_vals[i2];
                for (int c = 0; c < C; c++) {
                    acc[c] += prod * wptr[c];
                }
                wptr += C;
            }
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```