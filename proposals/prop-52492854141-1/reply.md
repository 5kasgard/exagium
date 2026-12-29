```hypothesis
Family: label-gausslut — a per-class diagonal-Gaussian (shrunk QDA) classifier compiled into per-feature lookup tables.
Features: the 64 raw pixel counts plus 16 2x2 block sums, 8 row sums and 8 column sums (96 features). Training only
computes per-class means/variances (with shrinkage toward the pooled variance), so it is deterministic, fast, and
seeds-free. Since features are small integers, inference is a table lookup and add per (feature, class): no multiplies,
about 1k adds per item, well under label-linear's 5k Ir and ~10x under label-gbdt. The block/row/col features add the
spatial pooling that the plain linear table lacks, so accuracy should land near label-mlp16 (~0.977) at far lower
cost; matching label-gbdt's 0.9791 within noise at <5k Ir/item would be a win. If dev accuracy is at or below
label-linear (0.9613), the pooled features and diagonal covariance assumption do not help and the family fails.
```

```python
"""label-gausslut: shrunk diagonal-Gaussian (QDA) classifier compiled to lookup tables.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Features (96): 64 raw pixel counts, 16 2x2 block sums, 8 row sums, 8 col sums. Per class c and feature f:
Gaussian with mean mu_fc and shrunk variance var_fc = (var_fc*n_c + gvar*A)/(n_c + A), A=8. All features are
small integers, so the score log P(c|x) is precomputed as a float32 table T[f][v][c] = -0.5*(v-mu)^2/var
- 0.5*log(var), v in 0..128 (clipped). Weights: int32 magic 0x51444C31, L, C; float32 T[L][129][C], logpri[C]."""
import json, struct, sys

import numpy as np

MAGIC, A, L, VMAX = 0x51444C31, 8.0, 96, 128


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = X.astype(np.float64).reshape(-1, 8, 8)
    blk = X.reshape(-1, 4, 2, 4, 2).sum(axis=(2, 4)).reshape(-1, 16)
    rows = X.sum(axis=2)
    cols = X.sum(axis=1)
    return np.concatenate([X.reshape(-1, 64), blk, rows, cols], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    n, Lf = F.shape
    assert Lf == L
    gvar = F.var(axis=0, ddof=0).mean()
    mus = np.zeros((C, L))
    s2 = np.zeros((C, L))
    pri = np.zeros(C)
    for c in range(C):
        m = y == c
        nc = m.sum()
        pri[c] = (nc + 1.0) / (n + C)
        if nc:
            mu = F[m].mean(axis=0)
            v = F[m].var(axis=0, ddof=0)
        else:
            mu = np.zeros(L)
            v = np.full(L, gvar)
        s2[c] = (v * nc + gvar * A) / (nc + A)
        mus[c] = mu
    s2 = np.maximum(s2, 1e-6)
    vs = np.arange(VMAX + 1, dtype=np.float64)
    # T[f, v, c] = log N(v; mu_fc, s2_fc)   (dropping the shared -0.5*log(2pi) term)
    dv = vs[None, :, None] - mus.T[:, None, :]           # L x (VMAX+1) x C
    T = (-0.5 * dv * dv / s2.T[:, None, :] - 0.5 * np.log(s2.T)[:, None, :]).astype(np.float32)
    out = struct.pack("<4i", MAGIC, L, C, VMAX) + T.astype("<f4").tobytes() + np.log(pri).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-gausslut inference: ./infer weights.bin in.rec N
 * Scores each 64-byte record under a per-class diagonal Gaussian via precomputed lookup tables
 * (see train.py). Output: one byte per record, argmax class (first max wins ties). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define L 96
#define VMAX 128

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static void features(const unsigned char *x, float *fv) {
    for (int i = 0; i < 64; i++) fv[i] = (float)x[i];
    int o = 64;
    for (int br = 0; br < 8; br += 2)
        for (int bc = 0; bc < 8; bc += 2) {
            float s = 0.0f;
            for (int r = br; r < br + 2; r++)
                for (int c = bc; c < bc + 2; c++) s += (float)x[r * 8 + c];
            fv[o++] = s;
        }
    for (int r = 0; r < 8; r++) {
        float s = 0.0f;
        for (int c = 0; c < 8; c++) s += (float)x[r * 8 + c];
        fv[o++] = s;
    }
    for (int c = 0; c < 8; c++) {
        float s = 0.0f;
        for (int r = 0; r < 8; r++) s += (float)x[r * 8 + c];
        fv[o++] = s;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x51444C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t lf = hd[1], C = hd[2], vm = hd[3];
    if (lf != L || vm != VMAX || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)L * (VMAX + 1) * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *pri = T + (long)L * (VMAX + 1) * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float fv[L], sc[256];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        pos += 4;
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(x + pos, fv);
        pos += 64;
        for (int c = 0; c < C; c++) sc[c] = pri[c];
        for (int f = 0; f < L; f++) {
            int v = (int)fv[f];
            if (v < 0) v = 0;
            if (v > VMAX) v = VMAX;
            const float *t = T + ((long)f * (VMAX + 1) + v) * C;
            for (int c = 0; c < C; c++) sc[c] += t[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```