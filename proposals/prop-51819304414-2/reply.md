```hypothesis
Family: label-gam2 — a cyclically boosted Generalized Additive Model with all 14 main effects
plus all 91 pairwise interaction tables (EBM-style), built directly on the card's byte bins.
Why: Adult is the canonical GAM/pairwise-interactions benchmark; boosted pair tables capture
the age×education, hours×education-type interactions that give GBDT its edge, while per-bin
smoothing on 255 quantile bins avoids tree variance. Inference is pure table lookups
(14 + 91 adds/item), so it should sit near mlp16 cost, far below gbdt.
Training is deterministic cyclic gradient boosting (no RNG), so byte-identical reproduction holds.
Result showing failure: dev accuracy <= 0.8664 (no gain over gbdt) or accuracy < 0.8524
(no accuracy/cost trade-off win vs label-linear).
```

```python
"""label-gam2: boosted GAM with pairwise interactions on byte bins for label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
Each byte value is its own bin (ordinal = quantile bins, categorical = category index, 255 = unseen).
Model: logit(x) = bias + sum_j M[j][x_j] + sum_{(a,b)} P[(a,b)][x_a*256 + x_b].
Cyclic-style gradient boosting on bincounted gradient/hessian sums, value = G/(H+lambda), clipped.
Weights: int32 magic 0x47414D32, d, npairs, 0; float32 M[d][256]; float32 bias;
then npairs * (int32 a, int32 b, float32 table[256*256])."""
import json, struct, sys

import numpy as np

MAGIC = 0x47414D32
ROUNDS, LR, LAMBDA, CLIP = 200, 0.1, 1.0, 3.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def boost_update(cols_idx, nbins, X, G, H, table, F):
    """One shared-gradient update of a set of bin tables (table: list of float64 arrays)."""
    for ci, col in zip(cols_idx, X):
        cnt = np.bincount(col, minlength=nbins).astype(np.float64)
        sG = np.bincount(col, weights=G, minlength=nbins)
        sH = np.bincount(col, weights=H, minlength=nbins)
        v = sG / (sH + LAMBDA)
        v = np.clip(v, -CLIP, CLIP)
        v[cnt == 0] = 0.0
        table[ci] += v
        F += LR * v[col]


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = len(y)
    pos = float(y.mean())
    bias = math_logit = np.log(pos / (1.0 - pos))
    F = np.full(n, math_logit, dtype=np.float64)
    pairs = [(a, b) for a in range(d) for b in range(a + 1, d)]
    M = [np.zeros(256, dtype=np.float64) for _ in range(d)]
    P = [np.zeros(256 * 256, dtype=np.float64) for _ in pairs]
    XP = [X[:, a].astype(np.intp) * 256 + X[:, b] for a, b in pairs]
    Xc = [X[:, j].astype(np.intp) for j in range(d)]
    for _ in range(ROUNDS):
        p = 1.0 / (1.0 + np.exp(-F))
        G = y - p                 # negative gradient of log-loss
        H = p * (1.0 - p)
        boost_update(list(range(d)), 256, Xc, G, H, M, F)
        boost_update(list(range(len(pairs))), 256 * 256, XP, G, H, P, F)
    out = struct.pack("<4i", MAGIC, d, len(pairs), 0)
    out += np.stack(M).astype("<f4").tobytes()
    out += struct.pack("<f", bias)
    for (a, b), tab in zip(pairs, P):
        out += struct.pack("<2i", a, b) + tab.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-gam2: boosted GAM with pairwise interaction tables. ./infer weights.bin in.rec N
 * Record format: 4-byte LE length then bytes; output record = 1 byte class index.
 * Weights: int32 magic 0x47414D32, d, npairs, 0; float32 M[d][256]; float32 bias;
 * then npairs * (int32 a, int32 b, float32 table[256*256]). */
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
    if (nw < 16 || memcmp(wb, "2MAG", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, npairs, zero;
    memcpy(&d, wb + 4, 4); memcpy(&npairs, wb + 8, 4); memcpy(&zero, wb + 12, 4);
    if (d < 1 || d > 4096 || npairs < 0 || npairs > d * (d - 1) / 2) { fprintf(stderr, "bad header\n"); return 3; }
    long need = 16L + 4L * d * 256 + 4 + (long)npairs * (8L + 4L * 65536);
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *M = (const float *)(wb + 16);
    float bias; memcpy(&bias, wb + 16 + 4L * d * 256, 4);
    const unsigned char *pb = wb + 16 + 4L * d * 256 + 4;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double s = bias;
        for (int j = 0; j < d; j++) s += M[(long)j * 256 + xi[j]];
        for (int p = 0; p < npairs; p++) {
            const unsigned char *e = pb + (long)p * (8 + 4 * 65536);
            int32_t a, b; memcpy(&a, e, 4); memcpy(&b, e + 4, 4);
            if (a < 0 || a >= d || b < 0 || b >= d) { fprintf(stderr, "bad pair\n"); return 3; }
            const float *t = (const float *)(e + 8);
            s += t[(uint32_t)xi[a] * 256 + xi[b]];
        }
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```