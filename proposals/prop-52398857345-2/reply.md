```hypothesis
Family: label-rf — a bagged random forest (bootstrap resampling + random feature subsets, majority vote, no boosting), a different family from label-gbdt and label-mlp*. The card already quantizes ordinals into 255 training-quantile bins and gives categorical indices as bytes, so every split is a single byte threshold and trees are pure lookup decisions — ideal for the byte-table contract. Forests reduce variance rather than bias, so on this noisy 14-column tabular task they should land near label-gbdt's bias-corrected accuracy (~0.86) while inference is just T short root-to-leaf walks: with ~64 shallow trees I expect roughly 4–6k instructions/item, matching or beating label-gbdt (0.8664 @ 7570 Ir/item) at comparable or lower cost. Hyperparameters (tree count, depth) are chosen only on the last 20% of train.in, then the forest is retrained on all of train. Failure mode: if dev accuracy stays below ~0.855 (variance reduction insufficient without boosting's bias correction) or cost per item exceeds 7570 Ir, the family does not pay for itself and should be dropped.
```

```python
"""Random-forest family (label-rf) for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Every feature is a byte code (ordinals pre-quantized by the card, categoricals by index, 255 = unseen), so each
tree split is `byte <= t`. Bootstrap aggregation + per-tree random feature subsets; leaves carry the majority
class; inference is majority vote over trees. Tree count and depth are picked on the tuning split (last 20% of
train.in in file order), then the forest is retrained on all of train.
Weights: int32 magic 0x52463131, d, nTrees, 0; int32 offsets[nTrees+1]; then per node 5 int32:
feature(-1 = leaf), threshold, left child (tree-local), right child, leaf class."""
import json, struct, sys

import numpy as np

MAGIC = 0x52463131
SEED = 1
CANDIDATES = ((64, 10), (64, 14), (128, 12), (128, 16))
FEAT_FRAC = 0.5


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = int.from_bytes(data[i:i + 4], "little")
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_tree(X, y, feats, maxdepth):
    feat, thr, left, right, cls = [], [], [], [], []

    def nn():
        feat.append(-1); thr.append(0); left.append(-1); right.append(-1); cls.append(0)
        return len(feat) - 1

    stack = [(np.arange(y.size), 0, nn())]
    while stack:
        idx, dep, ni = stack.pop()
        yc = np.bincount(y[idx], minlength=2).astype(np.float64)
        cls[ni] = int(np.argmax(yc))
        n = idx.size
        if dep >= maxdepth or n < 2 or yc.min() == 0.0:
            continue
        imp = 1.0 - float(((yc / n) ** 2).sum())
        best = (1e-12, -1, -1)
        for fj in feats:
            v = X[idx, fj]
            m = y[idx] == 0
            c0 = np.bincount(v[m], minlength=256).astype(np.float64)
            c1 = np.bincount(v[~m], minlength=256).astype(np.float64)
            cl = np.stack([np.cumsum(c0), np.cumsum(c1)])          # left counts for t = 0..255
            nl = cl.sum(0)
            nr = n - nl
            valid = (nl > 0) & (nr > 0)
            valid[255] = False
            if not valid.any():
                continue
            gl = 1.0 - ((cl / np.maximum(nl, 1)) ** 2).sum(0)
            cr = np.stack([c0.sum(), c1.sum()]) - cl
            gr = 1.0 - ((cr / np.maximum(nr, 1)) ** 2).sum(0)
            gain = np.where(valid, imp - (nl * gl + nr * gr) / n, -1.0)
            t = int(np.argmax(gain[:255]))
            g = float(gain[t])
            if g > best[0]:
                best = (g, int(fj), t)
        if best[1] < 0:
            continue
        g, fj, t = best
        mask = X[idx, fj] <= t
        li, ri = idx[mask], idx[~mask]
        feat[ni] = fj; thr[ni] = t
        ln = nn(); rn = nn(); left[ni] = ln; right[ni] = rn
        stack.append((li, dep + 1, ln))
        stack.append((ri, dep + 1, rn))
    return tuple(a.astype(np.int32) for a in (feat, thr, left, right, cls))


def build_forest(X, y, ntrees, depth):
    d = X.shape[1]
    nf = max(1, int(round(d * FEAT_FRAC)))
    rng = np.random.default_rng(SEED)
    trees = []
    for _ in range(ntrees):
        bs = rng.integers(0, y.size, y.size)
        feats = np.sort(rng.choice(d, size=nf, replace=False))
        trees.append(build_tree(X[bs], y[bs], feats, depth))
    return trees


def tree_apply(tree, X):
    feat, thr, left, right, cls = tree
    pos = np.zeros(X.shape[0], np.int64)
    while True:
        f = feat[pos]
        act = np.nonzero(f >= 0)[0]
        if act.size == 0:
            break
        p = pos[act]
        gl = X[act, feat[p]] <= thr[p]
        pos[act] = np.where(gl, left[p], right[p])
    return cls[pos]


def forest_predict(trees, X, C):
    votes = np.zeros((X.shape[0], C), np.int64)
    rows = np.arange(X.shape[0])
    for t in trees:
        p = tree_apply(t, X)
        votes[rows, p] += 1
    return votes.argmax(1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    i0 = n - n // 5                                     # tuning split: last 20% in file order
    scored = []
    for ntrees, depth in CANDIDATES:
        f = build_forest(X[:i0], y[:i0], ntrees, depth)
        acc = float((forest_predict(f, X[i0:], C) == y[i0:]).mean())
        scored.append((acc, -(ntrees * depth), ntrees, depth))
    scored.sort(reverse=True)
    ntrees, depth = scored[0][2], scored[0][3]
    trees = build_forest(X, y, ntrees, depth)           # final: train on all of train
    offs, flat = [0], []
    for tr in trees:
        nodes = np.stack(tr, axis=1)
        flat.append(nodes.astype("<i4").tobytes())
        offs.append(offs[-1] + nodes.shape[0])
    out = struct.pack("<4i", MAGIC, d, len(trees), 0)
    out += np.array(offs, dtype="<i4").tobytes()
    out += b"".join(flat)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Random-forest family (label-rf): ./infer weights.bin in.rec N
 * Majority vote over bagged byte-threshold trees. Format: see train.py.
 * Weights: int32 magic 0x52463131, d, nTrees, 0; int32 offsets[nTrees+1]; nodes of 5 int32:
 * feature(-1 = leaf), threshold, left child (tree-local), right child, leaf class. */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x52463131) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = hd[1], T = hd[2];
    if (d < 1 || d > 4096 || T < 1 || T > 100000 || nw < 16 + 4L * (T + 1)) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    const int32_t *off = hd + 4;
    long total = off[T];
    for (int32_t t = 0; t <= T; t++) if (off[t] < 0 || off[t] > total) { fprintf(stderr, "bad offsets\n"); return 3; }
    if (nw != 16 + 4L * (T + 1) + 20L * total) { fprintf(stderr, "bad weights size\n"); return 3; }
    const int32_t *nd = hd + 4 + (T + 1);
    if (nd[0] < 0 || nd[0] >= d) { fprintf(stderr, "bad root\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    long votes[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((long)k != d) { fprintf(stderr, "item %ld is %u bytes, not %ld\n", i, k, d); return 3; }
        for (int c = 0; c < 256; c++) votes[c] = 0;
        for (int32_t t = 0; t < T; t++) {
            long base = off[t], node = 0;
            int32_t f = nd[5 * base];
            while (f >= 0) {
                int32_t thr = nd[5 * base + 5 * node + 1];
                node = ((int32_t)xi[f] <= thr) ? nd[5 * base + 5 * node + 2] : nd[5 * base + 5 * node + 3];
                if (node < 0) { fprintf(stderr, "bad tree\n"); return 3; }
                f = nd[5 * base + 5 * node];
            }
            int32_t c = nd[5 * base + 5 * node + 4];
            if (c < 0 || c > 255) { fprintf(stderr, "bad class\n"); return 3; }
            votes[c]++;
        }
        unsigned char best = 0;
        for (int c = 1; c < 256; c++) if (votes[c] > votes[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```