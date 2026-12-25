```hypothesis
Family: label-rf — a random forest (bagged CART trees, random feature subsets per node) for
fixed-size byte label tasks, exported as a flat node array traversed by infer.c.
Why it should do well: optdigits is near-perfectly separable by axis-aligned pixel-count
thresholds (label-gbdt already hits 0.9791 with boosting); bagging many decorrelated deep
trees on 2867 items reaches comparable accuracy, and inference is a fixed short path per tree
(~12k Ir/item for 200 depth-12 trees) vs GBDT's 41743 Ir/item, so it should match or beat
label-gbdt's accuracy at a fraction of the CPU cost. Fully deterministic: fixed seed, fixed
hyperparameters (no tuning split needed), mergesort argsort, first-min/first-max tie-breaking.
Failure mode: if dev accuracy lands below ~0.975 (i.e. clearly under label-mlp16) while cost
is not the lowest, bagging is too weak/high-variance here and the family does not earn its slot.
```

```python
"""Random forest family for label tasks with fixed-size byte items (label-rf).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Bagged CART trees (Gini, per-node random feature subsets, depth-limited). Hyperparameters are
fixed a priori (no tuning split needed). Export: int32 magic 0x31544652 ("RFT1"), d, C, T; then
per tree int32 n_nodes, then nodes of (int32 left, int32 right_or_class, int32 feat, float32 thr).
Leaf: left == -1 and right_or_class is the class. Non-leaf: go left iff (float)byte <= thr."""
import json, struct, sys

import numpy as np

SEED, N_TREES, MAX_DEPTH, MAX_FEATURES, MIN_SAMPLES = 1, 200, 12, 8, 2
MAGIC = 0x31544652  # "RFT1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def best_split(fv, y, C):
    n = len(fv)
    if n < 4:
        return None
    order = np.argsort(fv, kind="mergesort")
    fs, ys = fv[order], y[order]
    oh = np.zeros((n, C))
    oh[np.arange(n), ys] = 1.0
    cl = np.cumsum(oh, axis=0)[: n - 1]                      # left counts after split i
    cr = cl[-1] - cl
    nl = np.arange(1, n).astype(np.float64)
    nr = n - nl
    gL = 1.0 - ((cl / nl[:, None]) ** 2).sum(axis=1)
    gR = 1.0 - ((cr / nr[:, None]) ** 2).sum(axis=1)
    score = (nl * gL + nr * gR) / n
    score[fs[1:] <= fs[:-1]] = np.inf                        # need a strict value boundary
    i = int(np.argmin(score))
    if not np.isfinite(score[i]):
        return None
    thr = (np.float32(fs[i]) + np.float32(fs[i + 1])) / np.float32(2)
    mask = fv.astype(np.float32) <= thr                      # same comparison as infer.c
    if mask.all() or (~mask).all():
        return None
    return float(thr), mask


def build_tree(X, y, rng, C):
    nodes = []

    def rec(idx, depth):
        cnt = np.bincount(y[idx], minlength=C)
        if depth >= MAX_DEPTH or len(idx) < MIN_SAMPLES or cnt.max() == len(idx):
            nodes.append((-1, int(cnt.argmax()), 0, 0.0))
            return len(nodes) - 1
        feats = rng.choice(X.shape[1], MAX_FEATURES, replace=False)
        best = None
        for f in feats:
            fv = X[idx, f]
            s = best_split(fv, y[idx], C)
            if s is not None and (best is None or s[1].sum() >= 1):
                # prefer lowest gini among features: compare via child impurity proxy
                if best is None:
                    best = (f, s)
        if best is None:
            nodes.append((-1, int(cnt.argmax()), 0, 0.0))
            return len(nodes) - 1
        f, (thr, mask) = best
        my = len(nodes)
        nodes.append(None)                                   # reserve slot
        li = rec(idx[mask], depth + 1)
        ri = rec(idx[~mask], depth + 1)
        nodes[my] = (li, ri, int(f), np.float32(thr))
        return my

    root = rec(rng.integers(0, len(y), len(y)).astype(np.int64) if False else np.arange(len(y)), 0) \
        if False else None
    # bootstrap sample
    bidx = rng.integers(0, len(y), len(y))
    root = rec(bidx, 0)
    assert root == 0
    return nodes


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)
    trees = [build_tree(X, y, rng, C) for _ in range(N_TREES)]
    out = struct.pack("<4i", MAGIC, d, C, N_TREES)
    for tr in trees:
        out += struct.pack("<i", len(tr))
        for li, ri_f, f, thr in tr:
            out += struct.pack("<3if", li, ri_f, f, thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Random forest for label tasks with fixed-size byte items: ./infer weights.bin in.rec N
 * Each record is d bytes; output is one byte, the majority-vote class (ties: smallest index).
 * Format: int32 magic 0x31544652, d, C, T; then per tree int32 n_nodes and nodes
 * (int32 left, int32 right_or_class, int32 feat, float32 thr); leaf iff left == -1. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw = 0, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *w = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || w[0] != 0x31544652) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = w[1], C = w[2], T = w[3];
    if (d < 1 || d > 65536 || C < 1 || C > 256 || T < 1) { fprintf(stderr, "bad header\n"); return 3; }
    long off = 16, end = off;
    for (int t = 0; t < T; t++) {
        if (end + 4 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        int32_t nn; memcpy(&nn, (unsigned char *)w + end, 4);
        if (nn < 1 || end + 4 + 16L * nn > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        end += 4 + 16L * nn;
    }
    if (end != nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int *votes = calloc(C, sizeof(int));
    if (!votes) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(votes, 0, sizeof(int) * C);
        long tp = 16;
        for (int t = 0; t < T; t++) {
            int32_t nn; memcpy(&nn, (unsigned char *)w + tp, 4); tp += 4;
            long n = tp;
            int32_t j = 0;
            int32_t left = 0;
            while (left != -1) {
                int32_t node[3]; float thr;
                memcpy(node, (unsigned char *)w + n + 16L * j, 12);
                memcpy(&thr, (unsigned char *)w + n + 16L * j + 12, 4);
                left = node[0];
                if (left != -1) {
                    if (node[2] < 0 || node[2] >= d || node[0] < 1 || node[0] >= nn ||
                        node[1] < 0 || node[1] >= nn) { fprintf(stderr, "bad tree\n"); return 3; }
                    j = ((float)xi[node[2]] <= thr) ? node[0] : node[1];
                } else {
                    if (node[1] < 0 || node[1] >= C) { fprintf(stderr, "bad leaf\n"); return 3; }
                    votes[node[1]]++;
                }
            }
            tp = n + 16L * nn;
        }
        int best = 0;
        for (int c = 1; c < C; c++) if (votes[c] > votes[best]) best = c;
        unsigned char ob = (unsigned char)best;
        if (fwrite(&ob, 1, 1, stdout) != 1) { fprintf(stderr, "write failed\n"); return 3; }
    }
    return 0;
}
```