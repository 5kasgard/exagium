```hypothesis
Family: label-pairgam — a pairwise-interaction additive model ("FAST"-style GAM) over coarse binned columns.
Each column is re-binned to B=16 codes (ordinal: training quantiles; categorical: top-15 training categories,
rest/unseen -> 15). The model is logit_c = bias_c + sum_j U[j,c,code_j] + sum_{j<l} P[jl,c,code_j*16+code_l]:
strong univariate + all 91 pairwise interaction tables, which capture exactly what linear models miss on Adult
(education x occupation, relationship x hours, etc.) and what makes GBDT accurate, but as flat lookup tables.
Full-batch Adam on the binned counts is deterministic and fast; inference is ~105 table lookups per item
(14 univariate + 91 pairs), far below label-linear's cost structure.
Expected: dev accuracy in the 0.86-0.875 range, i.e. matching label-gbdt at a fraction of its 7570 Ir/item
(likely ~600-1000 Ir/item). Falsified if dev accuracy <= label-linear (0.8524) — meaning pairwise binning
underfits vs trees — or if the pair tables overfit train but not dev.
```

```python
"""label-pairgam: pairwise-interaction additive model over coarse column codes.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Ordinal columns: re-binned to B=16 codes by training quantiles. Categorical: top-15 training categories
(ties -> smaller byte), other/unseen -> 15. Model: softmax over bias + univariate tables U[d][C][B] +
pairwise interaction tables P[C][nP][B*B] for all d*(d-1)/2 column pairs. Full-batch Adam, fixed epochs,
L2 on tables. Weights: int32 magic 0x50475231, d, B, C; uint8 LUT[d][256]; float32 bias[C];
float32 U[d*C*B]; float32 P[C*nP*B*B] (class-major, then pair-major, pair order j<l lexicographic)."""
import json, struct, sys

import numpy as np

B = 16
SEED = 1
EPOCHS = 2000
LR = 0.1
LU, LP = 0.05, 0.15


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0

    # per-column 256 -> code lookup tables
    luts = np.zeros((d, 256), dtype=np.uint8)
    for j in range(d):
        lut = np.full(256, B - 1, dtype=np.uint8)
        if card["input"]["types"][j] == "ordinal":
            v = X[:, j].astype(np.float64)
            edges = np.unique(np.quantile(v, [i / B for i in range(1, B)]))
            codes = np.searchsorted(edges, np.arange(256), side="right")
            lut[:] = np.minimum(codes, B - 1).astype(np.uint8)
        else:
            counts = np.bincount(X[:, j], minlength=256)
            order = sorted((v for v in range(256) if counts[v] > 0), key=lambda v: (-counts[v], v))
            for rank, v in enumerate(order[:B - 1]):
                lut[v] = rank
        luts[j] = lut
    codes = np.stack([luts[j][X[:, j]] for j in range(d)], axis=1)  # (n, d) uint8

    pairs = [(j, l) for j in range(d) for l in range(j + 1, d)]
    nP = len(pairs)
    PI = np.empty((n, nP), dtype=np.int64)
    for p, (j, l) in enumerate(pairs):
        PI[:, p] = codes[:, j].astype(np.int64) * B + codes[:, l]

    bias = np.zeros(C)
    U = np.zeros((d, C, B))
    P = np.zeros((C, nP, B * B))
    cu = (np.arange(d, dtype=np.int64)[:, None] * B + codes.T).T  # (n, d) indices into d*B
    pi_flat = PI.ravel()
    tile_w = np.tile(np.arange(nP, dtype=np.int64) * B * B, (n, 1))
    params = [("b", bias), ("U", U), ("P", P)]
    m = {k: np.zeros_like(v) for k, v in params}
    v_ = {k: np.zeros_like(v) for k, v in params}
    idxU = np.concatenate([cu + j0 for j0 in [0]])  # placeholder, replaced per class below

    for t in range(1, EPOCHS + 1):
        logits = np.empty((n, C))
        for c in range(C):
            logits[:, c] = bias[c] + U[:, c, :][np.arange(d), codes].sum(1) * 0  # replaced below
        # (correct vectorized computation)
        for c in range(C):
            logits[:, c] = bias[c] + U[:, c, codes].sum(1) + P[c][PI].sum(1)
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        prob = e / e.sum(axis=1, keepdims=True)
        G = (prob - Y) / n
        gU = np.zeros_like(U)
        gP = np.zeros_like(P)
        gb = G.sum(0)
        baseU = np.arange(d, dtype=np.int64)[:, None] * B + codes.T  # (d, n)
        for c in range(C):
            gU[:, c, :] = np.bincount(baseU.ravel(), weights=np.broadcast_to(G[:, c], (d, n)).T.ravel(),
                                      minlength=d * B).reshape(d, B)
            gP[c] = np.bincount(pi_flat + tile_w.ravel(),
                                weights=np.broadcast_to(G[:, c], (n, nP)).ravel(),
                                minlength=nP * B * B).reshape(nP, B * B)
        gU += LU * U
        gP += LP * P
        grads = [("b", gb), ("U", gU), ("P", gP)]
        for k, g in grads:
            m[k] *= 0.9; m[k] += 0.1 * g
            v_[k] *= 0.999; v_[k] += 0.001 * g * g
            for name, p in params:
                if name == k:
                    p -= LR * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v_[k] / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", 0x50475231, d, B, C)
    out += luts.tobytes()
    out += bias.astype("<f4").tobytes()
    out += U.astype("<f4").tobytes()
    out += np.ascontiguousarray(P).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-pairgam: ./infer weights.bin in.rec N
 * Scores: class c = bias[c] + sum_j U[j][c][code_j] + sum_p P[c][p][code_j*16+code_l].
 * Weights: int32 magic 0x50475231, d, B, C; uint8 LUT[d][256]; float32 bias[C];
 * float32 U[d*C*B]; float32 P[C*nP*B*B]. Output: one byte per record, the argmax class (first max wins). */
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
    long nw = 0, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(w, "PGR1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, B, C;
    memcpy(&d, w + 4, 4); memcpy(&B, w + 8, 4); memcpy(&C, w + 12, 4);
    if (d < 1 || d > 4096 || B != 16 || C < 1 || C > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long nP = (long)d * (d - 1) / 2;
    long want = 16L + (long)d * 256 + 4L * ((long)C + (long)d * C * B + (long)C * nP * B * B);
    if (nw != want) { fprintf(stderr, "bad weights size\n"); return 3; }
    const unsigned char *lut = w + 16;
    const float *bias = (const float *)(lut + (long)d * 256);
    const float *U = bias + C;
    const float *P = U + (long)d * C * B;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(sizeof(float) * (size_t)C);
    unsigned char *code = malloc((size_t)d);
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) code[j] = lut[(long)j * 256 + xi[j]];
        for (int c = 0; c < C; c++) {
            float z = bias[c];
            const float *Uc = U + (long)c * d * B;
            for (int j = 0; j < d; j++) z += Uc[(long)j * B + code[j]];
            const float *Pc = P + (long)c * nP * B * B;
            long p = 0;
            for (int j = 0; j < d; j++)
                for (int l = j + 1; l < d; l++, p++)
                    z += Pc[(long)p * B * B + (long)code[j] * B + code[l]];
            s[c] = z;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```