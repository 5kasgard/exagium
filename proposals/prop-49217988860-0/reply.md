```hypothesis
Family: label-rf (random forest). Optdigits pixels have local structure that axis-aligned splits capture well; ensembling many shallow trees reduces variance without deep hierarchies. If dev accuracy ≤ 0.9613 (label-linear) or CPU cost ≥ label-mlp16 (8685 Ir/item), the hypothesis fails.
```
```python
"""Random forest for fixed-size byte items (label-rf).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x52463100, n_trees, max_depth, n_classes, n_features;
then per tree: n_nodes (int32), then arrays of int32: feature, threshold, left, right, leaf_class (leaf: feature=-1)."""
import json, struct, sys

import numpy as np

SEED = 1
N_TREES = 10
MAX_DEPTH = 10
MIN_SAMPLES_LEAF = 5
MAX_FEATURES = 8  # sqrt(64)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini(y):
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, feature_idx, rng):
    best_gini = 1.0
    best_thresh = None
    for f in feature_idx:
        vals = np.unique(X[:, f])
        if len(vals) <= 1:
            continue
        # thresholds midpoints between unique values
        threshs = (vals[:-1] + vals[1:]) // 2
        for t in threshs:
            left = y[X[:, f] <= t]
            right = y[X[:, f] > t]
            if len(left) == 0 or len(right) == 0:
                continue
            g = (len(left) * gini(left) + len(right) * gini(right)) / len(y)
            if g < best_gini:
                best_gini = g
                best_thresh = t
                best_feat = f
    return best_feat, best_thresh, best_gini

def build_tree(X, y, depth, rng, n_classes):
    n_samples = len(y)
    if depth >= MAX_DEPTH or n_samples < MIN_SAMPLES_LEAF or gini(y) == 0.0:
        leaf_class = np.bincount(y, minlength=n_classes).argmax()
        return [(-1, 0, -1, -1, leaf_class)]
    # feature bagging
    n_feats = X.shape[1]
    feat_idx = rng.choice(n_feats, size=min(MAX_FEATURES, n_feats), replace=False)
    feat, thresh, _ = best_split(X, y, feat_idx, rng)
    if feat is None:
        leaf_class = np.bincount(y, minlength=n_classes).argmax()
        return [(-1, 0, -1, -1, leaf_class)]
    left_mask = X[:, feat] <= thresh
    right_mask = ~left_mask
    left_nodes = build_tree(X[left_mask], y[left_mask], depth + 1, rng, n_classes)
    right_nodes = build_tree(X[right_mask], y[right_mask], depth + 1, rng, n_classes)
    # node: feature, threshold, left_idx, right_idx, leaf_class (0 for internal)
    left_idx = 1
    right_idx = 1 + len(left_nodes)
    node = [(feat, thresh, left_idx, right_idx, 0)]
    return node + left_nodes + right_nodes

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_classes = card["classes"]
    n_features = X.shape[1]

    rng = np.random.default_rng(SEED)
    trees = []
    for t in range(N_TREES):
        # bootstrap sample
        idx = rng.integers(0, len(y), size=len(y))
        Xb, yb = X[idx], y[idx]
        # use a different seed per tree for determinism
        tree_rng = np.random.default_rng(SEED + t + 1)
        tree = build_tree(Xb, yb, 0, tree_rng, n_classes)
        trees.append(tree)

    # serialize
    # magic, n_trees, max_depth, n_classes, n_features
    out = struct.pack("<5i", 0x52463100, N_TREES, MAX_DEPTH, n_classes, n_features)
    for tree in trees:
        n_nodes = len(tree)
        out += struct.pack("<i", n_nodes)
        feats = np.array([n[0] for n in tree], dtype=np.int32)
        threshs = np.array([n[1] for n in tree], dtype=np.int32)
        lefts = np.array([n[2] for n in tree], dtype=np.int32)
        rights = np.array([n[3] for n in tree], dtype=np.int32)
        leafs = np.array([n[4] for n in tree], dtype=np.int32)
        out += feats.tobytes() + threshs.tobytes() + lefts.tobytes() + rights.tobytes() + leafs.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Random forest inference for label-rf: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: one byte class (majority vote, ties -> smallest class). */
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

typedef struct {
    int32_t n_nodes;
    int32_t *feature;
    int32_t *threshold;
    int32_t *left;
    int32_t *right;
    int32_t *leaf_class;
} Tree;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x52463100) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_trees = hd[1];
    int max_depth = hd[2];
    int n_classes = hd[3];
    int n_features = hd[4];
    (void)max_depth; (void)n_features;

    Tree *trees = calloc(n_trees, sizeof(Tree));
    unsigned char *ptr = wb + 20;
    unsigned char *end = wb + nw;
    for (int t = 0; t < n_trees; t++) {
        if (ptr + 4 > end) { fprintf(stderr, "truncated weights\n"); return 3; }
        trees[t].n_nodes = *(int32_t *)ptr; ptr += 4;
        int nn = trees[t].n_nodes;
        size_t need = 5LL * nn * sizeof(int32_t);
        if (ptr + need > end) { fprintf(stderr, "truncated weights\n"); return 3; }
        trees[t].feature = (int32_t *)ptr; ptr += nn * sizeof(int32_t);
        trees[t].threshold = (int32_t *)ptr; ptr += nn * sizeof(int32_t);
        trees[t].left = (int32_t *)ptr; ptr += nn * sizeof(int32_t);
        trees[t].right = (int32_t *)ptr; ptr += nn * sizeof(int32_t);
        trees[t].leaf_class = (int32_t *)ptr; ptr += nn * sizeof(int32_t);
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int *votes = calloc(n_classes, sizeof(int));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != n_features) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, n_features); return 3; }
        memset(votes, 0, n_classes * sizeof(int));
        for (int t = 0; t < n_trees; t++) {
            int node = 0;
            while (1) {
                int feat = trees[t].feature[node];
                if (feat == -1) { // leaf
                    votes[trees[t].leaf_class[node]]++;
                    break;
                }
                int thresh = trees[t].threshold[node];
                if (xi[feat] <= thresh) node = trees[t].left[node];
                else node = trees[t].right[node];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < n_classes; c++)
            if (votes[c] > votes[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```