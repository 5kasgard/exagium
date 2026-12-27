```hypothesis
Family: label-poly2 — a second-degree polynomial softmax classifier. Features are all pairwise
products x_i*x_j (i<j) of the raw pixel counts plus the raw pixels themselves; a multinomial
logistic model is trained on z-scored features with Adam. The standardization is folded back so
inference sees raw bytes. optdigits digits are best separated by pixel co-occurrence strokes,
which a purely linear model misses (0.9613) but quadratic terms capture; past poly attempts hit
0.9895, and this version infers via nonzero-pair lookup (only ~435 active pairs per item), so it
should land near 0.98–0.99 at well under gbdt's 41743 Ir/item. Failure signal: if dev accuracy
stays at or below label-linear (~0.96), the quadratic terms are not helping on this card.
```

```python
"""label-poly2: quadratic (pairwise-product) softmax for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features: x_i*x_j for all i<j, then x_i; z-scored on train; softmax + Adam, L2 1e-4, batch 64.
Standardization folded into raw-space weights for fast C inference over nonzero pairs.
Weights: int32 magic 0x504F4C32, d, C, npairs; float32 A[npairs][C], B[d][C], b[C];
then uint8 ii[npairs], jj[npairs] (pair (i,j), i<j, row-major order)."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import json, math, struct, sys

import numpy as np

MAGIC = 0x504F4C32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 200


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
    n = len(y)
    ii, jj = np.triu_indices(d, 1)
    npairs = len(ii)
    Xf = X.astype(np.float32)
    P = Xf[:, ii] * Xf[:, jj]
    Z = np.concatenate([P, Xf], axis=1)
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((Z - mu) / sd).astype(np.float32)
    F = Z.shape[1]
    rng = np.random.default_rng(SEED)
    W = np.zeros((F, C), np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            Pp = np.exp(S)
            Pp /= Pp.sum(axis=1, keepdims=True)
            Pp[np.arange(len(yy)), yy] -= 1.0
            g = (Pp / len(yy)).astype(np.float32)
            gW = z.T @ g + L2 * W
            gb = g.sum(axis=0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW
            vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb
            vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    # fold feature standardization back so inference uses raw byte values
    A = (W[:npairs] / sd[:npairs, None]).astype(np.float32)
    B = (W[npairs:] / sd[npairs:, None]).astype(np.float32)
    bias = (b
            - (W[:npairs] * (mu[:npairs] / sd[:npairs])[:, None]).sum(axis=0)
            - (W[npairs:] * (mu[npairs:] / sd[npairs:])[:, None]).sum(axis=0)).astype(np.float32)
    out = struct.pack("<4i", MAGIC, d, C, npairs)
    out += A.astype("<f4").tobytes() + B.astype("<f4").tobytes() + bias.astype("<f4").tobytes()
    out += ii.astype(np.uint8).tobytes() + jj.astype(np.uint8).tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Score = sum over pairs (i<j) A[p][c]*x_i*x_j + sum_i B[i][c]*x_i + b[c]; argmax, first max wins.
 * Pairs with a zero pixel contribute nothing and are skipped. Format: see train.py. */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t h0, hd, hC, hP;
    memcpy(&h0, wb, 4); memcpy(&hd, wb + 4, 4); memcpy(&hC, wb + 8, 4); memcpy(&hP, wb + 12, 4);
    if (h0 != 0x504F4C32 || hd < 1 || hd > 255 || hC < 1 || hC > 256 || hP < 0) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    int d = hd, C = hC, npairs = hP;
    if (npairs != d * (d - 1) / 2) { fprintf(stderr, "bad pair count\n"); return 3; }
    long want = 16L + 4L * (long)npairs * C + 4L * (long)d * C + 4L * C + 2L * npairs;
    if (nw != want) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *A = (const float *)(wb + 16);
    const float *B = A + (long)npairs * C;
    const float *b0 = B + (long)d * C;
    const unsigned char *pi = (const unsigned char *)(b0 + C);
    const unsigned char *pj = pi + npairs;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float acc[256];
    unsigned char best = 0;
    for (long it = 0; it < N; it++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", it, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = b0[c];
        for (int p = 0; p < npairs; p++) {
            unsigned char vi = xi[pi[p]], vj = xi[pj[p]];
            if (vi && vj) {
                float pr = (float)vi * (float)vj;
                const float *a = A + (long)p * C;
                for (int c = 0; c < C; c++) acc[c] += a[c] * pr;
            }
        }
        for (int i = 0; i < d; i++) {
            if (xi[i]) {
                float v = (float)xi[i];
                const float *brow = B + (long)i * C;
                for (int c = 0; c < C; c++) acc[c] += brow[c] * v;
            }
        }
        best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```