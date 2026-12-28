```hypothesis
Family: label-fm — a second-order factorization machine over the card's byte columns. Every column (ordinal bins included) is one-hot; the model is logit = b + sum_j w1[j][x_j] + 0.5*sum_k ((sum_j v_j[x_j]_k)^2 - sum_j v_j[x_j]_k^2), i.e. learned first-order per-byte tables plus K-dim per-byte embeddings whose pairwise dot products model feature interactions (adult's classic rules like education x hours x marital status) at a fraction of a tree ensemble's cost. Trained with Adam on logistic loss; K and lr chosen on the card's tuning split (last 20% of train.in), then refit on all of train. Inference is ~14 table lookups plus K*28 flops, so a few hundred instructions per item — far below label-gbdt's 7570. Success: dev accuracy within one standard error of 0.8664 (ideally above, since the record shows interaction models reach ~0.868 here) at <1000 Ir/item. Failure signal: dev accuracy <= label-linear (0.8524), meaning pairwise low-rank interactions cannot capture adult's rule-like structure.
```
```python
"""Factorization machine for label tasks with fixed-size byte items (queue P3 step 1).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
All columns are treated as categorical over their byte values (ordinal quantile bins included: the per-byte
tables absorb any monotone rescaling). logit = b + sum_j w1[j][x_j] + 0.5*sum_k ((sum_j v[j][x_j]_k)^2
- sum_j v[j][x_j]_k^2): first-order per-byte weights plus K-dim per-byte embeddings whose pairwise dots
model feature interactions. Adam on logistic loss. K and lr are chosen on the tuning split (last 20% of
train.in in file order), then the model is refit on all of train.
Weights format: int32 magic 0x314D4631 ("1FM1"), d, K; float32 b; float32 T1[d][256]; float32 V[d][256][K]."""
import json, math, struct, sys

import numpy as np

SEED, BATCH, EPOCHS, L2 = 1, 512, 40, 1e-5
K_GRID, LR_GRID = [8, 16], [0.02, 0.05]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_Z(X):
    """One-hot design matrix over seen byte values per column; returns Z, list of per-column value arrays."""
    cols = [np.unique(X[:, j]) for j in range(X.shape[1])]
    Z = np.concatenate([np.isin(X[:, j], cols[j]).astype(np.float32)[:, cols[j]] if False else
                        (X[:, j][:, None] == cols[j][None, :]).astype(np.float32)
                        for j in range(X.shape[1])], axis=1)
    return np.ascontiguousarray(Z, dtype=np.float32), cols


def forward(params, Z, K):
    b, w1, V = params
    q = Z @ V
    vv = (V * V).sum(axis=1)
    l = b[0] + Z @ w1 + 0.5 * ((q * q).sum(axis=1) - (Z * Z) @ vv)
    return l


def fit(Z, y, K, lr, seed):
    rng = np.random.default_rng(seed)
    kf = Z.shape[1]
    b = np.zeros(1, np.float32)
    w1 = np.zeros(kf, np.float32)
    V = (rng.standard_normal((kf, K)) * (1.0 / math.sqrt(K))).astype(np.float32)
    params = [b, w1, V]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    n = len(y)
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx].astype(np.float32)
            q = z @ V
            vv = (V * V).sum(axis=1)
            l = params[0][0] + z @ w1 + 0.5 * ((q * q).sum(axis=1) - (z * z) @ vv)
            l = np.clip(l, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-l))
            g = (p - yy).astype(np.float32)[:, None]
            grads = [g.sum(axis=0),
                     z.T @ g[:, 0],
                     z.T @ (g * q) - (z * g).T @ V + L2 * V]
            t += 1
            for i in range(3):
                m[i] *= 0.9; m[i] += 0.1 * grads[i]
                v[i] *= 0.999; v[i] += 0.001 * grads[i] * grads[i]
                params[i] -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    return params


def accuracy(params, Z, y):
    l = forward(params, Z)
    pred = (l > 0).astype(np.int64)
    return float((pred == y).mean())


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    n = len(y)
    nt = n - n // 5  # tuning split: last 20% of train.in in file order
    Z, cols = build_Z(X)
    Zt, yt = Z[nt:], y[nt:]

    best, best_cfg = -1.0, (K_GRID[0], LR_GRID[0])
    for K in K_GRID:
        for lr in LR_GRID:
            p = fit(Z[:nt], y[:nt], K, lr, SEED)
            a = accuracy(p, Zt, yt)
            if a > best:
                best, best_cfg = a, (K, lr)
    K, lr = best_cfg

    params = fit(Z, y, K, lr, SEED)
    b, w1, V = params
    T1 = np.zeros((d, 256), np.float32)
    VE = np.zeros((d, 256, K), np.float32)
    off = 0
    for j in range(d):
        vals = cols[j]
        T1[j, vals] = w1[off:off + len(vals)]
        VE[j, vals] = V[off:off + len(vals)]
        off += len(vals)
    out = (struct.pack("<3i", 0x314D4631, d, K)
           + np.array([b[0]], np.float32).astype("<f4").tobytes()
           + T1.astype("<f4").tobytes() + VE.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization machine for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte: 1 if logit > 0 else 0.
 * Weights (see train.py): int32 magic 0x314D4631, d, K; float32 b; float32 T1[d][256]; float32 V[d][256][K].
 * logit = b + sum_j T1[j][x_j] + 0.5 * sum_k (S_k^2 - sum_j v_k^2), S_k = sum_j V[j][x_j]_k. */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 12 || memcmp(wb, "1FM1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, K;
    memcpy(&d, wb + 4, 4); memcpy(&K, wb + 8, 4);
    if (d < 1 || d > 4096 || K < 1 || K > 256 ||
        nw != 12 + 4L * (1 + 256L * d * (1 + (long)K))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    float b;
    memcpy(&b, wb + 12, 4);
    const float *T1 = (const float *)(wb + 16);
    const float *V = T1 + 256L * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *S = malloc(sizeof(float) * K), *Q = malloc(sizeof(float) * K);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float logit = b;
        for (int kk = 0; kk < K; kk++) { S[kk] = 0.0f; Q[kk] = 0.0f; }
        for (int j = 0; j < d; j++) {
            long o = (long)j * 256 + xi[j];
            logit += T1[o];
            const float *v = V + o * K;
            for (int kk = 0; kk < K; kk++) { S[kk] += v[kk]; Q[kk] += v[kk] * v[kk]; }
        }
        for (int kk = 0; kk < K; kk++) logit += 0.5f * (S[kk] * S[kk] - Q[kk]);
        unsigned char out = logit > 0.0f ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    free(wb); if (x) free(x); free(S); free(Q);
    return 0;
}
```