```hypothesis
Family: label-rf — a bagged random forest of axis-aligned decision trees on the 64 raw pixel counts,
with majority voting over per-tree leaf classes.
Why: optdigits is exactly the regime where forests shine — ordinal pixel features, small training set,
multiclass, and tree ensembles historically sit within a whisker of GBDT on this UCI dataset while
being much cheaper at inference (no gradient re-evaluation, short average paths, no per-class scoring).
Inference is a walk of ~64 shallow trees with one byte compare per level, so I expect roughly
10–20k instructions/item versus label-gbdt's 41.7k at comparable accuracy (or clearly above
label-mlp16/label-knn accuracy). Settings (64 trees, depth 12, mtry 8) are fixed a priori, so no
tuning-split choices are needed; training is deterministic via a fixed per-tree seed.
What would show it does not work: dev accuracy at or below label-mlp16 (0.977) while costing as much
as label-gbdt, i.e. no point on the accuracy/cost frontier that the existing families don't already cover.
```

```python
"""label-rf: bagged random forest of axis-aligned decision trees for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: fixed per-tree seeds, single thread)
Each tree is grown on a bootstrap sample with Gini splits over a random feature subset (mtry), max depth 12,
min leaf 2; leaves store the argmax class; inference is majority vote (ties: smallest class index).
Weights format: int32 magic 0x52464D31, int32 ntrees, int32 nclasses; then per tree: int32 nnodes,
int16 feat[nnodes] (-1 = leaf), uint8 thr[nnodes] (left iff x[feat] <= thr), int32 left[nnodes],
int32 right[nnodes], uint8 cls[nnodes]."""
import json, struct, sys

import numpy as np

NTREES, MAX_DEPTH, MTRY, MIN_LEAF, SEED = 64, 12, 8, 2, 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_tree(X, y, ids, rng, C, D):
    feat, thr, left, right, cls = [], [], [], [], []

    def gini(cc, nn):
        p = cc / nn[:, None]
        return nn * (1.0 - (p * p).sum(1))

    def build(ids, depth):
        cnt = np.bincount(y[ids], minlength=C)
        if depth >= MAX_DEPTH or len(ids) < 2 * MIN_LEAF or cnt.max() == len(ids):
            feat.append(-1); thr.append(0); left.append(-1); right.append(-1)
            cls.append(int(cnt.argmax())); return len(cls) - 1
        best_f, best_t, best_s = -1, 0, None
        for f in rng.choice(D, MTRY, replace=False):
            v = X[ids, f].astype(np.int32)
            o = np.argsort(v, kind="stable")
            vs, yy = v[o], y[ids][o]
            b = np.nonzero(vs[1:] != vs[:-1])[0]
            if len(b) == 0:
                continue
            oh = np.zeros((len(yy), C), np.int64)
            oh[np.arange(len(yy)), yy] = 1
            cum = oh.cumsum(0)
            cl, cr = cum[b], cum[-1] - cum[b]
            nl, nr = b + 1, len(yy) - (b + 1)
            m = (nl >= MIN_LEAF) & (nr >= MIN_LEAF)
            if not m.any():
                continue
            sc = gini(cl[m], nl[m]) + gini(cr[m], nr[m])
            i = int(sc.argmin())
            if best_s is None or sc[i] < best_s:
                bm = np.nonzero(m)[0][i]
                best_f, best_t, best_s = int(f), int(vs[bm]), sc[i]
        if best_f < 0:
            feat.append(-1); thr.append(0); left.append(-1); right.append(-1)
            cls.append(int(cnt.argmax())); return len(cls) - 1
        me = len(feat)
        feat.append(best_f); thr.append(best_t); left.append(-1); right.append(-1); cls.append(0)
        lm = X[ids, best_f] <= best_t
        left[me] = build(ids[lm], depth + 1)
        right[me] = build(ids[~lm], depth + 1)
        return me

    build(ids, 0)
    return (np.array(feat, np.int16), np.array(thr, np.uint8),
            np.array(left, np.int32), np.array(right, np.int32), np.array(cls, np.uint8))


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, D = X.shape
    C = card["classes"]
    trees = []
    for t in range(NTREES):
        rng = np.random.default_rng(SEED * 1000003 + t)
        ids = rng.integers(0, n, n)
        trees.append(build_tree(X, y, ids, rng, C, D))
    out = struct.pack("<3i", 0x52464D31, NTREES, C)
    for feat, thr, left, right, cls in trees:
        nn = len(feat)
        out += struct.pack("<i", nn)
        out += feat.astype("<i2").tobytes() + thr.astype(np.uint8).tobytes()
        out += left.astype("<i4").tobytes() + right.astype("<i4").tobytes()
        out += cls.astype(np.uint8).tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rf: random forest inference. ./infer weights.bin in.rec N
 * Walks each tree (left iff x[feat] <= thr), majority vote over leaf classes (first max wins).
 * Weights format: see train.py. The whole file is parsed and the size is validated exactly. */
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

static long g32(const unsigned char *b, long off) {
    return (long)(uint32_t)(b[off] | b[off+1] << 8 | b[off+2] << 16 | (uint32_t)b[off+3] << 24);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 12 || g32(w, 0) != 0x52464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    long ntrees = g32(w, 4), C = g32(w, 8);
    if (ntrees < 1 || ntrees > 4096 || C < 1 || C > 256) { fprintf(stderr, "bad header\n"); return 3; }
    /* parse trees; validate that nodes consumed exactly the rest of the file */
    typedef struct { long off; long nn; } Tree;
    Tree *tr = malloc(sizeof(Tree) * ntrees);
    long off = 12;
    for (long t = 0; t < ntrees; t++) {
        if (off + 4 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        long nn = g32(w, off); off += 4;
        if (nn < 1 || off + (long)nn * (2 + 1 + 4 + 4 + 1) > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        tr[t].off = off; tr[t].nn = nn;
        off += nn * 12;
    }
    if (off != nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    long *votes = malloc(sizeof(long) * C);
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((long)k != 64 && i == 0) { /* record length checked below against tree features */ }
        memset(votes, 0, sizeof(long) * C);
        for (long t = 0; t < ntrees; t++) {
            const unsigned char *base = w + tr[t].off;
            long node = 0;
            for (;;) {
                int16_t f = (int16_t)(base[node * 12] | base[node * 12 + 1] << 8);
                if (f < 0) break;
                if ((long)f >= (long)k) { fprintf(stderr, "item %ld too short for feature %d\n", i, f); return 3; }
                node = xi[f] <= base[node * 12 + 2] ? g32(base, node * 12 + 3) : g32(base, node * 12 + 7);
                if (node < 0 || node >= tr[t].nn) { fprintf(stderr, "bad tree\n"); return 3; }
            }
            votes[base[node * 12 + 11]]++;
        }
        best = 0;
        for (long c = 1; c < C; c++) if (votes[c] > votes[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```