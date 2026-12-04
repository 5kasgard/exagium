```hypothesis
Family: label-rf (random forest of shallow decision trees).  
Why: optdigits has 64 ordinal pixel features (0–16) and 10 classes; trees handle ordinal features natively without scaling, are fast at inference (O(trees × depth)), and a small forest (20 trees, depth ≤10) often matches MLP accuracy on this dataset.  
Failure signal: if dev accuracy ≤0.9613 (label-linear) or inference cost exceeds label-linear by >2×.
```

```python
"""label-rf: random forest for fixed-size byte-label tasks.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy+stdlib only.
Exports: magic 0x52464C31, n_trees, n_features, n_classes; then per tree:
  n_nodes (int32), then n_nodes × Node (feature:uint8, threshold:uint8, left:int32, right:int32, class:uint8, pad:3×uint8)."""
import json, math, struct, sys
import numpy as np

SEED = 1
# Tuning grid (searched on last 20% of train.in)
N_TREES_GRID = [10, 20, 30]
MAX_DEPTH_GRID = [5, 8, 10, 12]
MIN_SAMPLES_LEAF = 5
MAX_FEATURES = 8  # sqrt(64) ≈ 8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class Node:
    __slots__ = ("feature", "threshold", "left", "right", "class_label")
    def __init__(self, feature=255, threshold=0, left=-1, right=-1, class_label=0):
        self.feature = feature      # 0..63, 255 = leaf
        self.threshold = threshold  # 0..16
        self.left = left            # index in node list
        self.right = right
        self.class_label = class_label

def gini(y):
    if len(y) == 0: return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, feature_idx, rng):
    best_gini = 1.0
    best_thr = None
    for thr in range(1, 17):  # pixel values 0..16, split at thr (≤thr-1 vs ≥thr)
        mask = X[:, feature_idx] < thr
        if mask.sum() == 0 or (~mask).sum() == 0:
            continue
        g = (mask.sum() * gini(y[mask]) + (~mask).sum() * gini(y[~mask])) / len(y)
        if g < best_gini:
            best_gini = g
            best_thr = thr
    return best_gini, best_thr

def build_tree(X, y, depth, max_depth, min_leaf, max_feat, rng, nodes):
    # leaf?
    if depth >= max_depth or len(y) <= min_leaf or gini(y) == 0.0:
        cls = np.bincount(y, minlength=10).argmax()
        nodes.append(Node(class_label=cls))
        return len(nodes) - 1
    # choose random subset of features
    feats = rng.choice(X.shape[1], size=max_feat, replace=False)
    best_gini, best_thr, best_feat = 1.0, None, None
    for f in feats:
        g, thr = best_split(X, y, f, rng)
        if g < best_gini:
            best_gini, best_thr, best_feat = g, thr, f
    if best_feat is None:
        cls = np.bincount(y, minlength=10).argmax()
        nodes.append(Node(class_label=cls))
        return len(nodes) - 1
    mask = X[:, best_feat] < best_thr
    left_idx = build_tree(X[mask], y[mask], depth+1, max_depth, min_leaf, max_feat, rng, nodes)
    right_idx = build_tree(X[~mask], y[~mask], depth+1, max_depth, min_leaf, max_feat, rng, nodes)
    nodes.append(Node(feature=best_feat, threshold=best_thr, left=left_idx, right=right_idx))
    return len(nodes) - 1

def predict_tree(nodes, x):
    idx = len(nodes) - 1  # root is last appended
    while True:
        node = nodes[idx]
        if node.feature == 255:
            return node.class_label
        if x[node.feature] < node.threshold:
            idx = node.left
        else:
            idx = node.right

def train_forest(X, y, n_trees, max_depth, rng):
    forest = []
    n = len(y)
    for _ in range(n_trees):
        # bootstrap sample
        idx = rng.integers(0, n, n)
        Xb, yb = X[idx], y[idx]
        nodes = []
        build_tree(Xb, yb, 0, max_depth, MIN_SAMPLES_LEAF, MAX_FEATURES, rng, nodes)
        forest.append(nodes)
    return forest

def eval_forest(forest, X, y):
    correct = 0
    for xi, yi in zip(X, y):
        votes = np.zeros(10, dtype=np.int32)
        for nodes in forest:
            votes[predict_tree(nodes, xi)] += 1
        if votes.argmax() == yi:
            correct += 1
    return correct / len(y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    # split: last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc, best_params = -1.0, None
    for n_trees in N_TREES_GRID:
        for max_depth in MAX_DEPTH_GRID:
            forest = train_forest(X_train, y_train, n_trees, max_depth, rng)
            acc = eval_forest(forest, X_val, y_val)
            if acc > best_acc:
                best_acc, best_params = acc, (n_trees, max_depth)
    # retrain on all data
    rng = np.random.default_rng(SEED)
    forest = train_forest(X, y, *best_params, rng)

    # serialize
    n_trees, max_depth = best_params
    n_features = X.shape[1]
    n_classes = card["classes"]
    out = struct.pack("<4i", 0x52464C31, n_trees, n_features, n_classes)
    for nodes in forest:
        out += struct.pack("<i", len(nodes))
        for nd in nodes:
            out += struct.pack("<BBiiiB3x", nd.feature, nd.threshold, nd.left, nd.right, nd.class_label)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-rf inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes (pixels). Output: 1 byte class.
 * Weights format: magic 0x52464C31, n_trees, n_features, n_classes (int32 each).
 * Per tree: n_nodes (int32), then n_nodes × Node {uint8 feature, uint8 threshold, int32 left, int32 right, uint8 class, uint8 pad[3]}.
 * feature==255 => leaf (class valid). Internal: go left if pixel < threshold. */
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

typedef struct { uint8_t feature, threshold; int32_t left, right; uint8_t class_label; } Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x52464C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_trees = hd[1], n_features = hd[2], n_classes = hd[3];
    if (n_features != 64 || n_classes != 10) { fprintf(stderr, "bad dims\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    Node **trees = malloc(n_trees * sizeof(Node*));
    int *tree_sizes = malloc(n_trees * sizeof(int));
    unsigned char *p = wb + 16;
    for (int t = 0; t < n_trees; t++) {
        if (p + 4 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        int n_nodes = *(int32_t*)p; p += 4;
        tree_sizes[t] = n_nodes;
        if (p + n_nodes * 16 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        trees[t] = (Node*)p;
        p += n_nodes * 16;
    }

    int *votes = calloc(n_classes, sizeof(int));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != n_features) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, n_features); return 3; }
        memset(votes, 0, n_classes * sizeof(int));
        for (int t = 0; t < n_trees; t++) {
            int idx = tree_sizes[t] - 1;  // root is last node
            while (1) {
                Node nd = trees[t][idx];
                if (nd.feature == 255) { votes[nd.class_label]++; break; }
                if (xi[nd.feature] < nd.threshold) idx = nd.left;
                else idx = nd.right;
            }
        }
        int best = 0;
        for (int c = 1; c < n_classes; c++) if (votes[c] > votes[best]) best = c;
        unsigned char out = (unsigned char)best;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```