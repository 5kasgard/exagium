```hypothesis
Family: label-cross2 — full pairwise cross-table logistic regression ("field-crossed" second-order linear model).
Each single column gets a learned table over its 256 byte values; every pair of columns (j<k) gets a full
256x256 interaction table (unseen/255 masked out). Adult's signal is largely in feature interactions
(marital x education, hours x occupation...), which plain linear misses and GBDT captures expensively.
Training is deterministic zero-init Adagrad over the sparse crossed features (14 + 91 rows per example);
inference is a sum of ~105 table lookups, so I expect ~500-900 instructions/item vs GBDT's 7570.
Prediction: accuracy >= 0.86 at <1000 Ir/item — matching label-gbdt (0.8664) at ~8x lower cost.
Failure mode: if pair-cross tables overfit (dev accuracy < 0.855) or cost exceeds ~2000 Ir/item, the
hypothesis is wrong; a null result is dev accuracy near the linear baseline (0.8524).
```

```python
"""label-cross2: pairwise cross-table logistic regression for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, zero-init, no RNG)
Each column j has a float table F[j][256][C]; each column pair (j,k) a table P[p][256*256][C] over the
cross value xj*256+xk; a byte value 255 in either column of a pair masks that pair out (unseen).
Score = bias + sum_j F[j][x_j] + sum_{j<k} P[j,k][x_j,x_k].  Trained with per-row Adagrad, minibatch 256.
Weights file: int32 magic 0x58545232, d, C, P (pairs, always d(d-1)/2); float32 bias[C];
float32 F[d*256*C]; float32 P[P*65536*C]."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, struct, sys

import numpy as np

LR, EPOCHS, BATCH = 0.5, 20, 256
MAGIC = 0x58545232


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.int64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    pairs = [(j, k) for j in range(d) for k in range(j + 1, d)]
    Pn = len(pairs)
    fidx = X + 256 * np.arange(d)[None, :]          # (n,d) rows into F
    pidx = np.empty((n, Pn), np.int64)
    pmask = np.empty((n, Pn), np.float32)
    for p, (j, k) in enumerate(pairs):
        pidx[:, p] = p * 65536 + X[:, j] * 256 + X[:, k]
        pmask[:, p] = ((X[:, j] != 255) & (X[:, k] != 255)).astype(np.float32)
    NF, NP = d * 256, Pn * 65536
    Fm = np.zeros((NF, C), np.float32)
    Pm = np.zeros((NP, C), np.float32)
    AF = np.zeros(NF, np.float32)
    AP = np.zeros(NP, np.float32)
    bias = np.zeros(C, np.float32)
    ab = np.zeros(C, np.float32)
    Y = np.zeros((n, C), np.float32)
    Y[np.arange(n), y] = 1.0
    dmask = np.ones((1, d), np.float32)
    for _ in range(EPOCHS):
        for s0 in range(0, n, BATCH):
            sl = slice(s0, min(s0 + BATCH, n))
            fb, pb = fidx[sl], pidx[sl]
            mb = np.concatenate([np.ones((len(fb), 1), np.float32).repeat(d, 1), pmask[sl]], axis=1)
            s = Fm[fb].sum(axis=1) + (Pm[pb] * pmask[sl][:, :, None]).sum(axis=1) + bias
            s = s - s.max(axis=1, keepdims=True)
            e = np.exp(s)
            Pr = e / e.sum(axis=1, keepdims=True)
            g = (Pr - Y[sl]).astype(np.float32)
            idx = np.concatenate([fb.ravel(), pb.ravel()])
            gv = np.concatenate([np.repeat(g[:, None, :], d, 1).ravel(),
                                 (g[:, None, :] * pmask[sl][:, :, None]).ravel()])
            uq, inv = np.unique(idx, return_inverse=True)
            agg = np.zeros((len(uq), C), np.float32)
            np.add.at(agg, inv, gv)
            mf = uq < NF
            uf = uq[mf]
            AF[uf] += agg[mf] * agg[mf]
            Fm[uf] -= (LR * agg[mf] / np.sqrt(AF[uf] + 1e-12)).astype(np.float32)
            up = uq[~mf] - NF
            AP[up] += agg[~mf] * agg[~mf]
            Pm[up] -= (LR * agg[~mf] / np.sqrt(AP[up] + 1e-12)).astype(np.float32)
            gb = g.sum(axis=0)
            ab += gb * gb
            bias -= LR * gb / np.sqrt(ab + 1e-12)
    out = (struct.pack("<4i", MAGIC, d, C, Pn) + bias.astype("<f4").tobytes()
           + Fm.astype("<f4").tobytes() + Pm.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cross2 inference: ./infer weights.bin in.rec N
 * Reads header (magic, d, C, P), float32 bias[C], F[d*256*C], P[P*65536*C].
 * Per item: score[c] = bias[c] + sum_j F[(j*256+xj)*C+c]
 *                     + sum_{j<k, xj!=255, xk!=255} P[(p*65536 + xj*256+xk)*C+c].
 * Output: one byte, argmax class (first max wins). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw = 0, nx = 0, N = atol(argv[3]), pos = 0;
    if (N < 0) { fprintf(stderr, "bad N\n"); return 3; }
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x58545232) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], Pn = hd[3];
    long npair_expect = (d >= 2) ? (long)d * (d - 1) / 2 : 0;
    if (d < 1 || d > 64 || C < 1 || C > 256 || Pn < 0 || (long)Pn != npair_expect ||
        nw != 16 + 4L * ((long)C + (long)d * 256 * C + (long)Pn * 65536 * C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *bias = (const float *)(hd + 4);
    const float *F = bias + C;
    const float *P = F + (long)d * 256 * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * (size_t)C);
    if (!acc) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *t = F + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }
        int p = 0;
        for (int j = 0; j < d; j++) {
            if (xi[j] == 255) { p += d - j - 1; continue; }
            for (int kk = j + 1; kk < d; kk++, p++) {
                if (xi[kk] == 255) continue;
                const float *t = P + (((long)p * 65536 + (long)xi[j] * 256 + xi[kk]) * C);
                for (int c = 0; c < C; c++) acc[c] += t[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        fputc(best, stdout);
    }
    fflush(stdout);
    return 0;
}
```