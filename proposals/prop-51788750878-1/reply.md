```hypothesis
Family: label-xtrees — a bagged ensemble of extremely-randomized decision trees (ExtraTrees) on raw pixel counts.
Why: optdigits is nearly separable by axis-aligned pixel thresholds; ExtraTrees randomize both feature and threshold,
giving decorrelated voters that bag toward ~0.98 dev, comparable to or above label-gbdt, while inference is a simple
per-tree descent (integer comparisons only) — expected ~10-20k instructions/item, cheaper than gbdt's 41.7k.
Trees are depth-limited (12) with per-node random feature subsets (K=6), integer thresholds, plurality vote, ties to
the smallest class; fully deterministic (single numpy default_rng(SEED=1)), so reproduce trains byte-identical.
Failure mode: if dev accuracy lands below label-gbdt (0.9791) or above its per-item cost, the family does not pay off.
```

```python
"""label-xtrees: bagged extremely-randomized trees (ExtraTrees) for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread, numpy only)
Each tree is grown on a bootstrap sample with depth-limited recursive random splits: at every node K features are
drawn at random and the best of their random integer thresholds (lowest weighted gini) is kept. Leaves store the
plurality class (ties: smallest class index). Weights format: int32 magic 0x31525458, n_trees, C; then per tree
int32 n_nodes followed by n_nodes records of (feat, thresh, left, right, cls) as int32, feat=-1 for a leaf."""
import json, struct, sys

import numpy as np

NTREES, DEPTH, KFEAT, MINSPLIT, SEED = 100, 12, 6, 2, 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build(X, y, idx, rng, depth, C, d):
    feat, thr, left, right, cls = [], [], [], [], []

    def rec(ii, dep):
        my = len(feat)
        cnt = np.bincount(y[ii], minlength=C)
        if dep == 0 or ii.size < 2 * MINSPLIT or int(cnt.max()) == ii.size:
            feat.append(-1); thr.append(0); left.append(-1); right.append(-1)
            cls.append(int(np.argmax(cnt)))
            return
        best = None
        kf = rng.choice(d, size=min(KFEAT, d), replace=False)
        for f in kf:
            v = X[ii, f]
            lo, hi = int(v.min()), int(v.max())
            if lo == hi:
                continue
            t = int(rng.integers(lo, hi))
            m = v <= t
            nl, nr = int(m.sum()), ii.size - int(m.sum())
            if nl == 0 or nr == 0:
                continue
            cl = np.bincount(y[ii[m]], minlength=C).astype(np.float64)
            cr = np.bincount(y[ii[~m]], minlength=C).astype(np.float64)
            s = nl * (1.0 - ((cl / nl) ** 2).sum()) + nr * (1.0 - ((cr / nr) ** 2).sum())
            if best is None or s < best[0]:
                best = (s, int(f), t, m)
        if best is None:
            feat.append(-1); thr.append(0); left.append(-1); right.append(-1)
            cls.append(int(np.argmax(cnt)))
            return
        _, f, t, m = best
        feat.append(f); thr.append(t); left.append(-1); right.append(-1); cls.append(-1)
        left[my] = len(feat); rec(ii[m], dep - 1)
        right[my] = len(feat); rec(ii[~m], dep - 1)

    rec(idx, depth)
    return (np.array(feat, np.int32), np.array(thr, np.int32),
            np.array(left, np.int32), np.array(right, np.int32), np.array(cls, np.int32))


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    rng = np.random.default_rng(SEED)
    out = struct.pack("<3i", 0x31525458, NTREES, C)
    for _ in range(NTREES):
        idx = rng.permutation(n)
        f, t, l, r, c = build(X, y, idx, rng, DEPTH, C, d)
        nodes = np.stack([f, t, l, r, c], axis=1)
        out += struct.pack("<i", len(f)) + nodes.astype("<i4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-xtrees inference: ./infer weights.bin in.rec N
 * Reads the ExtraTrees ensemble (format: see train.py), walks every tree to a leaf for each record and outputs the
 * plurality class byte (ties: smallest class index). Validates weights size and node indices; never reads out of bounds. */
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

typedef struct { long n; const int32_t *nodes; } Tree;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = w[0] | w[1] << 8 | w[2] << 16 | (int32_t)w[3] << 24;
    int32_t nt = w[4] | w[5] << 8 | w[6] << 16 | (int32_t)w[7] << 24;
    int32_t C = w[8] | w[9] << 8 | w[10] << 16 | (int32_t)w[11] << 24;
    if (magic != 0x31525458 || nt < 1 || nt > 4096 || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    Tree *trees = malloc(sizeof(Tree) * nt);
    long off = 12;
    for (long t = 0; t < nt; t++) {
        if (off + 4 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        int32_t nn = w[off] | w[off + 1] << 8 | w[off + 2] << 16 | (int32_t)w[off + 3] << 24;
        off += 4;
        if (nn < 1 || nn > 65536 || off + 20L * nn > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        trees[t].n = nn; trees[t].nodes = (const int32_t *)(w + off); off += 20L * nn;
    }
    if (off != nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    for (long t = 0; t < nt; t++) { /* validate node indices once */
        const int32_t *nd = trees[t].nodes;
        for (long i = 0; i < trees[t].n; i++) {
            int32_t f = nd[5 * i], l = nd[5 * i + 2], r = nd[5 * i + 3], c = nd[5 * i + 4];
            if (f == -1) { if (c < 0 || c >= C) { fprintf(stderr, "bad node\n"); return 3; } }
            else if (f < 0 || l < 0 || l >= trees[t].n || r < 0 || r >= trees[t].n) { fprintf(stderr, "bad node\n"); return 3; }
        }
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int32_t votes[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        for (int c = 0; c < C; c++) votes[c] = 0;
        for (long t = 0; t < nt; t++) {
            const int32_t *nd = trees[t].nodes;
            long node = 0;
            while (nd[5 * node] != -1) {
                int f = nd[5 * node];
                if (f >= (int)k) { fprintf(stderr, "item %ld too short for feature %d\n", i, f); return 3; }
                node = xi[f] <= nd[5 * node + 1] ? nd[5 * node + 2] : nd[5 * node + 3];
            }
            votes[nd[5 * node + 4]]++;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (votes[c] > votes[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```