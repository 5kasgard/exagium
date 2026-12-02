```hypothesis
Family: label-rf (bootstrap-aggregated decision trees). Optdigits pixels are ordinal 0..16; shallow trees (depth 5) capture local interactions without overfitting. Bagging 10 trees reduces variance. Tuning n_trees and max_depth on the last 20% of train.in should beat label-linear (0.9613) while keeping inference fast (few hundred nodes, simple comparisons). Failure: dev accuracy ≤ 0.9613 or inference > 2× label-linear cost.
```

```python
"""label-rf: bootstrap-aggregated decision trees for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Tunes n_trees in {5,10,20} and max_depth in {4,5,6}
on last 20% of train.in, then trains on all data. Exports forest as flat nodes."""
import json, math, struct, sys
import numpy as np

SEED = 1
N_TREES_GRID = [5, 10, 20]
MAX_DEPTH_GRID = [4, 5, 6]
MIN_SAMPLES_LEAF = 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class Node:
    __slots__ = ("is_leaf", "feature", "threshold", "left", "right", "counts")
    def __init__(self, is_leaf, feature=0, threshold=0, left=-1, right=-1, counts=None):
        self.is_leaf = is_leaf
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.counts = counts

def gini(counts):
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    return 1.0 - np.sum(p * p)

def best_split(X, y, n_classes, rng):
    n, d = X.shape
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    parent_counts = np.bincount(y, minlength=n_classes)
    parent_gini = gini(parent_counts)
    for feat in range(d):
        vals = X[:, feat]
        # thresholds at midpoints between 0..16
        for t in range(16):
            thresh = t + 0.5
            left_mask = vals <= thresh
            right_mask = ~left_mask
            n_left = left_mask.sum()
            n_right = right_mask.sum()
            if n_left < MIN_SAMPLES_LEAF or n_right < MIN_SAMPLES_LEAF:
                continue
            left_counts = np.bincount(y[left_mask], minlength=n_classes)
            right_counts = np.bincount(y[right_mask], minlength=n_classes)
            g = (n_left * gini(left_counts) + n_right * gini(right_counts)) / n
            if g < best_gini:
                best_gini = g
                best_feat = feat
                best_thresh = thresh
    if best_feat == -1:
        return None
    return best_feat, best_thresh, best_gini

def build_tree(X, y, depth, max_depth, n_classes, rng):
    counts = np.bincount(y, minlength=n_classes)
    # stopping criteria
    if depth >= max_depth or X.shape[0] < 2 * MIN_SAMPLES_LEAF or np.max(counts) == X.shape[0]:
        return Node(is_leaf=True, counts=counts)
    split = best_split(X, y, n_classes, rng)
    if split is None:
        return Node(is_leaf=True, counts=counts)
    feat, thresh, _ = split
    left_mask = X[:, feat] <= thresh
    right_mask = ~left_mask
    left = build_tree(X[left_mask], y[left_mask], depth+1, max_depth, n_classes, rng)
    right = build_tree(X[right_mask], y[right_mask], depth+1, max_depth, n_classes, rng)
    return Node(is_leaf=False, feature=feat, threshold=thresh, left=left, right=right)

def flatten_tree(node, nodes):
    idx = len(nodes)
    nodes.append(node)
    if not node.is_leaf:
        node.left = flatten_tree(node.left, nodes)
        node.right = flatten_tree(node.right, nodes)
    return idx

def predict_tree(nodes, x):
    idx = 0
    while True:
        node = nodes[idx]
        if node.is_leaf:
            return node.counts
        if x[node.feature] <= node.threshold:
            idx = node.left
        else:
            idx = node.right

def train_forest(X, y, n_trees, max_depth, n_classes, rng):
    n = X.shape[0]
    forest = []
    for _ in range(n_trees):
        # bootstrap sample
        idx = rng.integers(0, n, n, endpoint=False)
        Xb, yb = X[idx], y[idx]
        tree = build_tree(Xb, yb, 0, max_depth, n_classes, rng)
        nodes = []
        flatten_tree(tree, nodes)
        forest.append(nodes)
    return forest

def evaluate_forest(forest, X, y):
    correct = 0
    for i in range(X.shape[0]):
        votes = np.zeros(10, dtype=np.int32)
        for nodes in forest:
            counts = predict_tree(nodes, X[i])
            votes += counts
        pred = np.argmax(votes)
        if pred == y[i]:
            correct += 1
    return correct / X.shape[0]

def write_weights(forest, n_features, n_classes, path):
    # header: magic, n_trees, max_depth, n_classes, n_features
    magic = 0x464F5245  # 'FORE'
    n_trees = len(forest)
    max_depth = 0
    for nodes in forest:
        # compute depth from tree structure (not needed for inference, but store for info)
        pass
    # We'll just store 0 for max_depth (unused in inference)
    header = struct.pack("<5I", magic, n_trees, 0, n_classes, n_features)
    with open(path, "wb") as f:
        f.write(header)
        for nodes in forest:
            f.write(struct.pack("<I", len(nodes)))
            for node in nodes:
                if node.is_leaf:
                    # node_type=0, feature=0, threshold=0, left=0, right=0, counts[10]
                    counts = node.counts.astype(np.uint32)
                    f.write(struct.pack("<BBBBi10I", 0, 0, 0, 0, 0, *counts))
                else:
                    # node_type=1, feature, threshold (as uint8), left, right, counts zero
                    feat = node.feature
                    thresh = int(node.threshold + 0.5)  # threshold stored as integer midpoint*2? Actually threshold is t+0.5, we store t (0..15)
                    # We'll store threshold as the integer t (0..15) meaning split at t+0.5
                    left = node.left
                    right = node.right
                    f.write(struct.pack("<BBBBi10I", 1, feat, thresh, 0, left, right, *[0]*10))

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_classes = card["classes"]
    n_features = card["input"]["bytes"]
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = (10, 5)
    for n_trees in N_TREES_GRID:
        for max_depth in MAX_DEPTH_GRID:
            forest = train_forest(X_train, y_train, n_trees, max_depth, n_classes, rng)
            acc = evaluate_forest(forest, X_tune, y_tune)
            if acc > best_acc:
                best_acc = acc
                best_params = (n_trees, max_depth)
    # retrain on full data
    forest = train_forest(X, y, best_params[0], best_params[1], n_classes, rng)
    write_weights(forest, n_features, n_classes, sys.argv[4])

if __name__ == "__main__":
    main()
```

```c
/* label-rf inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the majority class across trees.
 * Weights format: header (magic, n_trees, _, n_classes, n_features), then per tree:
 *   n_nodes (uint32), then n_nodes * 52-byte records:
 *     uint8 is_leaf, uint8 feature, uint8 threshold, uint8 pad, int32 left, int32 right, uint32 counts[10].
 * For leaf, is_leaf=1, counts hold class frequencies. For split, is_leaf=0, feature/thresh used, left/right are node indices. */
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
    uint8_t is_leaf;
    uint8_t feature;
    uint8_t threshold;
    uint8_t pad;
    int32_t left;
    int32_t right;
    uint32_t counts[10];
} Node;

typedef struct {
    int n_nodes;
    Node *nodes;
} Tree;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x464F5245) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_trees = hdr[1];
    int n_classes = hdr[3];
    int n_features = hdr[4];
    if (n_classes != 10 || n_features != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }

    Tree *trees = calloc(n_trees, sizeof(Tree));
    unsigned char *p = wb + 20;
    long remaining = nw - 20;
    for (int t = 0; t < n_trees; t++) {
        if (remaining < 4) { fprintf(stderr, "truncated tree header\n"); return 3; }
        int n_nodes = *(uint32_t *)p;
        p += 4; remaining -= 4;
        long need = (long)n_nodes * 52;
        if (remaining < need) { fprintf(stderr, "truncated tree nodes\n"); return 3; }
        trees[t].n_nodes = n_nodes;
        trees[t].nodes = (Node *)p;
        p += need; remaining -= need;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    uint32_t votes[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != n_features) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, n_features); return 3; }
        memset(votes, 0, sizeof(votes));
        for (int t = 0; t < n_trees; t++) {
            Node *nodes = trees[t].nodes;
            int idx = 0;
            while (1) {
                Node *node = &nodes[idx];
                if (node->is_leaf) {
                    for (int c = 0; c < 10; c++) votes[c] += node->counts[c];
                    break;
                }
                if (xi[node->feature] <= node->threshold) idx = node->left;
                else idx = node->right;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < 10; c++) if (votes[c] > votes[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```