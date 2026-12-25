```hypothesis
Family: label-forest — an Extremely Randomized Tree ensemble (ExtraTrees: bootstrap samples, random
feature subsets, random split thresholds picked from the data, majority-averaged leaf posteriors).
Why here: Adult is exactly the regime where axis-aligned ensembles of shallow trees shine — mixed
ordinal/categorical bytes, nonlinear interactions (capital-gain × education), and the existing
label-gbdt (0.8664) already proves tree splits work; bagged random trees are a different bias with
different failure modes (complementarity gap to oracle is +0.081), typically landing within ~1pt of
boosting on Adult (~0.86–0.87) while inference is just a per-tree root-to-leaf walk over ≤14
compares per tree: ~2–4k instructions/item, comparable to or cheaper than gbdt's 7570.
Weights are pure node arrays (feat, split, is_cat, children, leaf p) — no floats in the hot path
except the leaf posterior.
Falsification: if dev accuracy stays below ~0.855 (i.e. random-threshold bias hurts more than the
variance reduction helps on this feature encoding) the family fails its goal of matching/beating
label-gbdt and should be dropped.
```
```python
"""label-forest: ExtraTrees (extremely randomized trees) for binary label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Per tree: bootstrap resample, recursive splits. At each node sample MTRY columns; for ordinal columns try
NTHR random thresholds from the node's unique byte values (x <= v), for categorical columns try one random
value (x == v); take the best Gini gain above 1e-9. Leaves store a Laplace-smoothed P(class 1).
Weights: int32 magic 0x31545845, nTrees, C (=2), d; then per tree int32 nNodes and nNodes records of
(5 x int32: feat, split, is_cat, left, right; float32 leafp); feat = -1 marks a leaf."""
import json, struct, sys

import numpy as np

MAGIC = 0x31545845  # "EXT1"
NTREES, MAXDEPTH, MIN_SPLIT, MTRY, NTHR, SEED = 100, 14, 16, 4, 4, 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d, C = card["input"]["bytes"], card["classes"]
    types = card["input"]["types"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    rng = np.random.default_rng(SEED)
    trees = []
    for _ in range(NTREES):
        feat, split, iscat, left, right, leafp = [], [], [], [], [], []

        def new_leaf(yl):
            p = (float(yl.sum()) + 1.0) / (len(yl) + 2.0)
            feat.append(-1); split.append(0); iscat.append(0)
            left.append(-1); right.append(-1); leafp.append(p)
            return len(feat) - 1

        def grow(idx, depth):
            yl = y[idx]
            if depth >= MAXDEPTH or len(idx) < MIN_SPLIT or yl.min() == yl.max():
                return new_leaf(yl)
            nl = len(yl); s = int(yl.sum())
            Gp = 1.0 - (s / nl) ** 2 - ((nl - s) / nl) ** 2
            bestg, bestsp = 1e-9, None
            for f in rng.choice(d, MTRY, replace=False):
                xv = X[idx, f]
                u = np.unique(xv)
                if len(u) < 2:
                    continue
                cat = types[f] == "categorical"
                if cat:
                    v = int(u[rng.integers(0, len(u))])
                    m = xv == v
                else:
                    picks = u[rng.integers(0, len(u) - 1, size=NTHR)]
                    v = int(picks[rng.integers(0, len(picks))])
                    m = xv <= v
                nL = int(m.sum())
                if nL == 0 or nL == nl:
                    continue
                nR = nl - nL
                sL = int(yl[m].sum()); sR = s - sL
                GL = 1.0 - (sL / nL) ** 2 - ((nL - sL) / nL) ** 2
                GR = 1.0 - (sR / nR) ** 2 - ((nR - sR) / nR) ** 2
                g = Gp - (nL * GL + nR * GR) / nl
                if g > bestg:
                    bestg, bestsp = g, (int(f), v, 1 if cat else 0, m)
            if bestsp is None:
                return new_leaf(yl)
            f, v, c, m = bestsp
            i = len(feat)
            feat.append(f); split.append(v); iscat.append(c)
            left.append(0); right.append(0); leafp.append(0.0)
            li = grow(idx[m], depth + 1)
            ri = grow(idx[~m], depth + 1)
            left[i] = li; right[i] = ri
            return i

        idx = rng.integers(0, n, size=n)
        grow(idx, 0)
        trees.append((feat, split, iscat, left, right, leafp))
    out = struct.pack("<4i", MAGIC, NTREES, C, d)
    for tr in trees:
        out += struct.pack("<i", len(tr[0]))
        for f, v, c, l, r, p in zip(*tr):
            out += struct.pack("<5if", f, v, c, l, r, p)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-forest: ExtraTrees inference for binary label tasks. ./infer weights.bin in.rec N
 * Each record is d bytes; output is one byte, the predicted class. Sum of leaf posteriors over all
 * trees; class 1 iff mean posterior > 0.5. Weights format: see train.py (magic 0x31545845). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int32_t feat, split, iscat, left, right; float p; } Node;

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
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nt, C, d;
    memcpy(&magic, w, 4); memcpy(&nt, w + 4, 4); memcpy(&C, w + 8, 4); memcpy(&d, w + 12, 4);
    if (magic != 0x31545845 || nt < 1 || nt > 4096 || C != 2 || d < 1 || d > 255) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long *toff = malloc(sizeof(long) * nt);
    int32_t *nn = malloc(sizeof(int32_t) * nt);
    long off = 16;
    for (int32_t t = 0; t < nt; t++) {
        if (off + 4 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        memcpy(&nn[t], w + off, 4);
        if (nn[t] < 1 || nn[t] > 1000000) { fprintf(stderr, "bad tree\n"); return 3; }
        if (off + 4 + 24L * nn[t] > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        toff[t] = off + 4; off += 4 + 24L * nn[t];
    }
    if (off != nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double psum = 0.0;
        for (int32_t t = 0; t < nt; t++) {
            const unsigned char *base = w + toff[t];
            int32_t node = 0;
            for (;;) {
                Node nd;
                if (node < 0 || node >= nn[t]) { fprintf(stderr, "bad node\n"); return 3; }
                memcpy(&nd, base + 24L * node, sizeof nd);
                if (nd.feat < 0) { psum += nd.p; break; }
                if (nd.feat >= d) { fprintf(stderr, "bad feature\n"); return 3; }
                int goleft = nd.iscat ? (xi[nd.feat] == (uint32_t)nd.split)
                                      : (xi[nd.feat] <= (uint32_t)nd.split);
                node = goleft ? nd.left : nd.right;
            }
        }
        unsigned char pred = (psum > 0.5 * (double)nt) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```