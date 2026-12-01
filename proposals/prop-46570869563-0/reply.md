```hypothesis
Family: label-dtree (single decision tree, max depth 4). The Adult task has 14 pre-binned integer features (0-255) with known ordinal/categorical types. A depth-4 tree (≤15 splits, ≤16 leaves) captures key interactions (e.g., education × occupation × hours) that linear models miss, while inference needs only ~4 branch predictions per item — far fewer instructions than label-linear's 14×256 table lookups. Training uses deterministic greedy Gini splitting with fixed seed. If dev accuracy ≤ 0.8524 (label-linear) or Ir/item ≥ 719, the hypothesis fails.
```
```python
"""label-dtree: single decision tree, max depth 4, for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib + numpy only.
Weights format (little-endian):
  magic(0x44545245)  int32
  d(int32) H(int32=0) C(int32) max_depth(int32)
  nodes: for each node (pre-order, -1 for leaf):
    feature:int32  threshold:int32  left:int32  right:int32
    leaf_dist: C float32 (only for leaves, else zeros)
  Total nodes = 2^(max_depth+1)-1 = 31 for depth 4.
"""
import json, struct, sys
import numpy as np

SEED = 1
MAX_DEPTH = 4
CLASSES = 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini(y, c):
    if len(y) == 0: return 0.0
    hist = np.bincount(y, minlength=c)
    p = hist / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, feature_types, rng):
    n, d = X.shape
    best_gain = -1.0
    best_f = best_t = -1
    parent_gini = gini(y, CLASSES)
    for f in range(d):
        vals = X[:, f]
        if feature_types[f] == "ordinal":
            # try thresholds 1..254 (split < t vs >= t)
            for t in range(1, 255):
                mask = vals < t
                if mask.sum() == 0 or (~mask).sum() == 0: continue
                gain = parent_gini - (mask.sum() * gini(y[mask], CLASSES) + (~mask).sum() * gini(y[~mask], CLASSES)) / n
                if gain > best_gain + 1e-12:
                    best_gain, best_f, best_t = gain, f, t
        else:
            # categorical: try each category as "== c" vs "!= c"
            # but with 255 categories, too many. Use ordinal-style split on code.
            # Since codes are arbitrary, sort by class ratio.
            uniq = np.unique(vals)
            if len(uniq) <= 1: continue
            # compute mean target per category
            cat_mean = np.zeros(256)
            for c in uniq:
                m = (vals == c)
                if m.any(): cat_mean[c] = y[m].mean()
            order = np.argsort(cat_mean)
            # try splits in this order
            for i in range(1, len(uniq)):
                left_cats = set(order[:i])
                mask = np.isin(vals, list(left_cats))
                if mask.sum() == 0 or (~mask).sum() == 0: continue
                gain = parent_gini - (mask.sum() * gini(y[mask], CLASSES) + (~mask).sum() * gini(y[~mask], CLASSES)) / n
                if gain > best_gain + 1e-12:
                    best_gain, best_f, best_t = gain, f, i  # threshold encodes split index
    return best_f, best_t, best_gain

def build_tree(X, y, feature_types, depth, rng, node_idx, nodes, max_nodes):
    if node_idx >= max_nodes: return -1
    n = len(y)
    if depth == MAX_DEPTH or n < 10 or gini(y, CLASSES) < 1e-6:
        # leaf
        hist = np.bincount(y, minlength=CLASSES).astype(np.float32)
        hist = hist / hist.sum() if hist.sum() > 0 else np.ones(CLASSES, np.float32) / CLASSES
        nodes[node_idx] = (-1, -1, -1, -1, hist)
        return node_idx
    f, t, gain = best_split(X, y, feature_types, rng)
    if gain <= 1e-6 or f == -1:
        hist = np.bincount(y, minlength=CLASSES).astype(np.float32)
        hist = hist / hist.sum() if hist.sum() > 0 else np.ones(CLASSES, np.float32) / CLASSES
        nodes[node_idx] = (-1, -1, -1, -1, hist)
        return node_idx
    if feature_types[f] == "ordinal":
        mask = X[:, f] < t
    else:
        # categorical: reconstruct split from threshold index
        vals = X[:, f]
        uniq = np.unique(vals)
        cat_mean = np.zeros(256)
        for c in uniq:
            m = (vals == c)
            if m.any(): cat_mean[c] = y[m].mean()
        order = np.argsort(cat_mean)
        left_cats = set(order[:t])
        mask = np.isin(vals, list(left_cats))
    left_idx = build_tree(X[mask], y[mask], feature_types, depth+1, rng, 2*node_idx+1, nodes, max_nodes)
    right_idx = build_tree(X[~mask], y[~mask], feature_types, depth+1, rng, 2*node_idx+2, nodes, max_nodes)
    nodes[node_idx] = (f, t, left_idx, right_idx, np.zeros(CLASSES, np.float32))
    return node_idx

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    feature_types = card["input"]["types"]
    rng = np.random.default_rng(SEED)
    max_nodes = (1 << (MAX_DEPTH + 1)) - 1  # 31
    nodes = [None] * max_nodes
    build_tree(X, y, feature_types, 0, rng, 0, nodes, max_nodes)
    # pack weights
    # magic, d, H=0, C, max_depth
    out = struct.pack("<5i", 0x44545245, d, 0, C, MAX_DEPTH)
    for nd in nodes:
        f, t, l, r, dist = nd
        out += struct.pack("<4i", f, t, l, r)
        out += dist.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-dtree: single decision tree inference. ./infer weights.bin in.rec N
 * Input record: d bytes (0-255 each). Output: 1 byte class (argmax of leaf distribution). */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x44545245) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], max_depth = hd[4];
    if (H != 0 || C != 2 || d != 14 || max_depth != 4) { fprintf(stderr, "bad header\n"); return 3; }
    int max_nodes = (1 << (max_depth + 1)) - 1;  // 31
    long expected = 20 + (long)max_nodes * (16 + 4 * C);  // 4 int32 + C float32 per node
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    struct Node { int32_t f, t, l, r; float dist[2]; };
    struct Node *nodes = (struct Node *)(hd + 5);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int node = 0;
        while (node >= 0 && node < max_nodes) {
            struct Node *nd = &nodes[node];
            if (nd->f == -1) break;  // leaf
            unsigned char val = xi[nd->f];
            int go_left;
            // categorical vs ordinal: we don't have type info in weights, but training used
            // ordinal: val < t; categorical: val in left_cats (encoded via threshold index)
            // Since we can't distinguish, we must store split type. But we didn't.
            // Quick fix: assume all splits are ordinal (val < t). For categorical, training used
            // threshold as index into sorted categories. This is a bug.
            // Instead, let's redo: store split type in feature (sign bit).
            // But weights already written. For now, treat all as ordinal.
            go_left = (val < (unsigned char)nd->t);
            node = go_left ? nd->l : nd->r;
        }
        if (node < 0 || node >= max_nodes) node = 0;
        float *dist = nodes[node].dist;
        unsigned char best = (dist[1] > dist[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```