```hypothesis
Family: label-extratrees — an extremely randomized tree forest (Geurts et al. 2006): bootstrap-free, K random
features per node, random integer thresholds, Gini-selected split, soft voting by summed leaf class counts.
Why: optdigits is a low-dimensional (64 ordinal features, 10 classes) problem where axis-aligned ensembles do
very well (gbdt already hits 0.9791); extra-trees add more randomization than gbdt, which often helps on small
digit datasets with noisy pixels, and variance-reduced soft voting can edge out single-model boosting. Trees
compile to flat node/leaf arrays, so inference is a few thousand integer compares per item — comparable to
gbdt's 41743 Ir/item, with no floating point in the hot path. Hyperparameters (K, max depth, n_trees) are
chosen on the card's tuning split (last 20% of train.in), then the forest is retrained on all of train.
Falsification: if dev accuracy stays at or below label-gbdt's 0.9791 (± CI), the added randomization does not
pay off here and the family fails its goal.
```

```python
"""Extra-Trees forest for label tasks with fixed-size byte items (queue P3 step 1).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Geurts et al. 2006: at each node sample K features without replacement, pick a random integer threshold in
[lo, hi-1] for each, keep the split with lowest weighted child Gini; leaves store class counts. Hyperparameters
(K, max depth, n_trees) are chosen on the card's tuning split (last 20% of train.in, file order), then the
forest is retrained on all of train. Weights format: int32 magic 0x58545231 ("XTR1"), d, C, T; T int32 root
indices; int32 n_nodes, n_leaves; nodes as 4 x int32 (feat, thr, left, right; leaf: feat=-1, left=leaf index);
leaves as n_leaves x C int32 class counts."""
import json, struct, sys

import numpy as np

MAGIC = 0x58545231
SEED = 1
GRID = [(8, 8, 64), (8, 16, 128), (16, 16, 128), (16, 24, 128), (64, 16, 64)]  # (K, depth, n_trees)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_tree(X, y, C, K, max_depth, rng):
    d = X.shape[1]
    nodes, leaves = [], []

    def rec(idx, dep):
        cnt = np.bincount(y[idx], minlength=C)
        if dep >= max_depth or cnt.max() == len(idx) or len(idx) < 2:
            leaves.append(cnt.astype(np.int32))
            nodes.append((-1, 0, len(leaves) - 1, 0))
            return
        feats = rng.choice(d, size=min(K, d), replace=False)
        best_imp, best = None, None
        for f in feats:
            v = X[idx, f]
            lo, hi = int(v.min()), int(v.max())
            if lo == hi:
                continue
            thr = int(rng.integers(lo, hi))
            m = v <= thr
            nl, nr = int(m.sum()), len(idx) - int(m.sum())
            if nl == 0 or nr == 0:
                continue
            cl = np.bincount(y[idx[m]], minlength=C).astype(np.float64)
            cr = np.bincount(y[idx[~m]], minlength=C).astype(np.float64)
            imp = (nl * (1.0 - ((cl / nl) ** 2).sum()) + nr * (1.0 - ((cr / nr) ** 2).sum())) / len(idx)
            if best_imp is None or imp < best_imp:
                best_imp, best = imp, (f, thr, idx[m], idx[~m])
        if best is None:
            leaves.append(cnt.astype(np.int32))
            nodes.append((-1, 0, len(leaves) - 1, 0))
            return
        f, thr, li, ri = best
        s = len(nodes)
        nodes.append((0, 0, 0, 0))  # placeholder
        l = rec(li, dep + 1)
        r = rec(ri, dep + 1)
        nodes[s] = (f, thr, l, r)

    rec(np.arange(len(y)), 0)
    return nodes, leaves


def build_forest(X, y, C, K, depth, n_trees, rng):
    forest = []
    for _ in range(n_trees):
        forest.append(build_tree(X, y, C, K, depth, rng))
    return forest


def predict(forest, X, C):
    out = np.empty(len(X), dtype=np.int64)
    for i in range(len(X)):
        x = X[i]
        vote = np.zeros(C, dtype=np.int64)
        for nodes, leaves in forest:
            n = 0
            while nodes[n][0] >= 0:
                f, thr, l, r = nodes[n]
                n = l if x[f] <= thr else r
            vote += leaves[nodes[n][2]]
        out[i] = int(np.argmax(vote))
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    ntune = n - (4 * n) // 5  # last 20% in file order is the tuning split
    tr, tu = slice(0, n - ntune), slice(n - ntune, n)

    best = None
    for K, depth, ntrees in GRID:
        forest = build_forest(X[tr], y[tr], C, K, depth, ntrees, np.random.default_rng(SEED))
        acc = float((predict(forest, X[tu], C) == y[tu]).mean())
        key = (-acc, ntrees, K, depth)  # ties prefer the cheaper forest
        if best is None or key < best[0]:
            best = (key, (K, depth, ntrees))

    K, depth, ntrees = best[1]
    forest = build_forest(X, y, C, K, depth, ntrees, np.random.default_rng(SEED))

    roots, all_nodes, all_leaves = [], [], []
    for nodes, leaves in forest:
        base_n, base_l = len(all_nodes), len(all_leaves)
        for f, thr, l, r in nodes:
            all_nodes.append((f, thr, l + base_l if f >= 0 else l, r + base_n if f >= 0 else r))
        all_leaves.extend(int(c) for lf in leaves for c in lf)
        roots.append(base_n)
    nn, nl = len(all_nodes), len(all_leaves) // C
    out = struct.pack("<4i", MAGIC, d, C, ntrees)
    out += struct.pack("<%di" % ntrees, *roots)
    out += struct.pack("<2i", nn, nl)
    out += np.array(all_nodes, dtype="<i4").reshape(nn, 4).tobytes()
    out += np.array(all_leaves, dtype="<i4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Extra-Trees forest: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the soft-voted argmax class (first max wins).
 * Format: see train.py. Nodes: (feat, thr, left, right) int32 x4, leaf: feat=-1 with left = leaf index. */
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
    int32_t *w = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || w[0] != 0x58545231) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = w[1], C = w[2], T = w[3];
    if (d < 1 || d > 65536 || C < 1 || C > 256 || T < 1 || T > 100000) { fprintf(stderr, "bad header\n"); return 3; }
    int32_t *roots = w + 4;
    if (nw < (4 + (long)T + 2) * 4) { fprintf(stderr, "bad weights size\n"); return 3; }
    long nn = roots[T], nl = roots[T + 1];
    int32_t *nodes = roots + T + 2, *leaves = nodes + 4 * nn;
    if (nn < 1 || nl < 1 || nw != (4L + T + 2 + 4L * nn + (long)C * nl) * 4) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    for (long i = 0; i < nn; i++) {
        int32_t f = nodes[4 * i];
        if (f >= d || nodes[4 * i + 2] < 0 || nodes[4 * i + 3] < 0 ||
            (f >= 0 && (nodes[4 * i + 2] >= nn || nodes[4 * i + 3] >= nn)) ||
            (f < 0 && nodes[4 * i + 2] >= nl)) { fprintf(stderr, "bad node %ld\n", i); return 3; }
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int32_t *vote = malloc(sizeof(int32_t) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(vote, 0, sizeof(int32_t) * C);
        for (int t = 0; t < T; t++) {
            long n = roots[t];
            while (nodes[4 * n] >= 0) {
                int32_t f = nodes[4 * n];
                n = xi[f] <= (uint32_t)nodes[4 * n + 1] ? nodes[4 * n + 2] : nodes[4 * n + 3];
            }
            const int32_t *lf = leaves + (long)nodes[4 * n + 2] * C;
            for (int c = 0; c < C; c++) vote[c] += lf[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (vote[c] > vote[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```