```hypothesis
Family: label-rf (Random Forest). Optdigits pixels have strong local interactions (strokes, loops) that linear models miss; a shallow forest of 10–20 trees with depth ≤10 captures these non-linearities with minimal inference cost (≈100 node visits/item). If dev accuracy does not exceed label-linear (0.9613) or inference cost exceeds 2× label-linear, the hypothesis fails.
```

```python
"""Random Forest for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x52465354, n_trees, max_depth, max_features, min_samples_split,
min_samples_leaf, n_features, n_classes; then per tree: n_nodes, and for each node
(int16 feature, float32 threshold, int32 left, int32 right, int32[10] class_counts).
Feature -1 marks leaf; left/right are indices into the same tree's node array.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid for tuning split
GRID = {
    "n_trees": [5, 10, 20],
    "max_depth": [5, 10, 15],
    "max_features": [4, 8, 16],
}
MIN_SAMPLES_SPLIT = 2
MIN_SAMPLES_LEAF = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def gini(y, n_classes):
    if len(y) == 0:
        return 0.0
    counts = np.bincount(y, minlength=n_classes)
    probs = counts / len(y)
    return 1.0 - np.sum(probs * probs)


def best_split(X, y, feature_idxs, n_classes, rng):
    best_gini = 1.0
    best_feat = -1
    best_thresh = 0.0
    for feat in feature_idxs:
        vals = X[:, feat]
        uniq = np.unique(vals)
        if len(uniq) <= 1:
            continue
        thresholds = (uniq[:-1] + uniq[1:]) / 2.0
        for thresh in thresholds:
            left_mask = vals <= thresh
            right_mask = ~left_mask
            if left_mask.sum() < MIN_SAMPLES_LEAF or right_mask.sum() < MIN_SAMPLES_LEAF:
                continue
            g = (left_mask.sum() * gini(y[left_mask], n_classes) +
                 right_mask.sum() * gini(y[right_mask], n_classes)) / len(y)
            if g < best_gini:
                best_gini = g
                best_feat = feat
                best_thresh = thresh
    return best_feat, best_thresh, best_gini


class Node:
    __slots__ = ("feature", "threshold", "left", "right", "class_counts")
    def __init__(self, feature=-1, threshold=0.0, left=-1, right=-1, class_counts=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.class_counts = class_counts if class_counts is not None else np.zeros(10, np.int32)

    def is_leaf(self):
        return self.feature == -1

    def to_bytes(self):
        # int16 feature, float32 threshold, int32 left, int32 right, int32[10] class_counts
        return (struct.pack("<h f i i", self.feature, self.threshold, self.left, self.right) +
                self.class_counts.astype("<i").tobytes())


def build_tree(X, y, n_classes, max_depth, max_features, rng, depth=0):
    if depth == max_depth or len(y) < MIN_SAMPLES_SPLIT:
        counts = np.bincount(y, minlength=n_classes)
        return Node(class_counts=counts)
    if np.all(y == y[0]):
        counts = np.bincount(y, minlength=n_classes)
        return Node(class_counts=counts)
    n_feats = X.shape[1]
    feature_idxs = rng.choice(n_feats, size=min(max_features, n_feats), replace=False)
    feat, thresh, _ = best_split(X, y, feature_idxs, n_classes, rng)
    if feat == -1:
        counts = np.bincount(y, minlength=n_classes)
        return Node(class_counts=counts)
    left_mask = X[:, feat] <= thresh
    right_mask = ~left_mask
    if left_mask.sum() < MIN_SAMPLES_LEAF or right_mask.sum() < MIN_SAMPLES_LEAF:
        counts = np.bincount(y, minlength=n_classes)
        return Node(class_counts=counts)
    left_child = build_tree(X[left_mask], y[left_mask], n_classes, max_depth, max_features, rng, depth+1)
    right_child = build_tree(X[right_mask], y[right_mask], n_classes, max_depth, max_features, rng, depth+1)
    # We'll assign indices later in a flattened list
    node = Node(feature=feat, threshold=thresh, left=left_child, right=right_child)
    return node


def flatten_tree(root):
    """Return list of nodes in pre-order, with left/right as indices."""
    nodes = []
    def dfs(node):
        idx = len(nodes)
        nodes.append(node)
        if not node.is_leaf():
            node.left = dfs(node.left)
            node.right = dfs(node.right)
        return idx
    dfs(root)
    # Now replace left/right with indices
    for node in nodes:
        if not node.is_leaf():
            # left and right are currently Node objects, replace with their indices
            # We need a mapping from node object to index. Since we did pre-order, we can't easily.
            # Instead, we'll do a second pass: we have the list in pre-order, but children are after parent.
            # Actually, in the dfs above, we appended parent first, then recursively children.
            # So left child is at idx+1? Not necessarily because left subtree may have many nodes.
            # Better: during dfs, return the index of the node in the list.
            pass
    # Let's redo flatten_tree with a simpler approach: build list and use indices.
    nodes = []
    def dfs2(node):
        idx = len(nodes)
        nodes.append(node)
        if not node.is_leaf():
            left_idx = dfs2(node.left)
            right_idx = dfs2(node.right)
            node.left = left_idx
            node.right = right_idx
        return idx
    dfs2(root)
    return nodes


def train_forest(X, y, n_classes, n_trees, max_depth, max_features, rng):
    n_samples = X.shape[0]
    forest = []
    for t in range(n_trees):
        # Bootstrap sample
        idxs = rng.integers(0, n_samples, n_samples)
        X_boot = X[idxs]
        y_boot = y[idxs]
        root = build_tree(X_boot, y_boot, n_classes, max_depth, max_features, rng)
        nodes = flatten_tree(root)
        forest.append(nodes)
    return forest


def evaluate_forest(forest, X, y, n_classes):
    n_samples = X.shape[0]
    correct = 0
    for i in range(n_samples):
        votes = np.zeros(n_classes, np.int32)
        for tree in forest:
            node_idx = 0
            while True:
                node = tree[node_idx]
                if node.is_leaf():
                    votes += node.class_counts
                    break
                if X[i, node.feature] <= node.threshold:
                    node_idx = node.left
                else:
                    node_idx = node.right
        pred = np.argmax(votes)
        if pred == y[i]:
            correct += 1
    return correct / n_samples


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_classes = card["classes"]
    n_features = card["input"]["bytes"]

    # Split: last 20% for tuning
    n_train = len(X)
    split = int(0.8 * n_train)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None

    for n_trees in GRID["n_trees"]:
        for max_depth in GRID["max_depth"]:
            for max_features in GRID["max_features"]:
                forest = train_forest(X_train, y_train, n_classes, n_trees, max_depth, max_features, rng)
                acc = evaluate_forest(forest, X_tune, y_tune, n_classes)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (n_trees, max_depth, max_features)

    print(f"Best params: n_trees={best_params[0]}, max_depth={best_params[1]}, max_features={best_params[2]}, tune_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data
    rng = np.random.default_rng(SEED)
    final_forest = train_forest(X, y, n_classes, *best_params, rng)

    # Write weights.bin
    n_trees, max_depth, max_features = best_params
    magic = 0x52465354  # 'RFST'
    header = struct.pack("<I i i i i i i i",
                         magic, n_trees, max_depth, max_features,
                         MIN_SAMPLES_SPLIT, MIN_SAMPLES_LEAF,
                         n_features, n_classes)
    out = header
    for tree in final_forest:
        out += struct.pack("<i", len(tree))
        for node in tree:
            out += node.to_bytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Random Forest inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the majority-vote class.
 * Weights format: see train.py. */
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
    int16_t feature;
    float threshold;
    int32_t left;
    int32_t right;
    int32_t class_counts[10];
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 32) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    uint32_t magic = *(uint32_t*)wb;
    if (magic != 0x52465354) { fprintf(stderr, "bad weights: magic\n"); return 3; }
    int32_t *hd = (int32_t*)(wb + 4);
    int32_t n_trees = hd[0];
    int32_t max_depth = hd[1];
    int32_t max_features = hd[2];
    int32_t min_samples_split = hd[3];
    int32_t min_samples_leaf = hd[4];
    int32_t d = hd[5];
    int32_t C = hd[6];
    if (C < 1 || C > 256) { fprintf(stderr, "bad weights: classes\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int32_t *votes = malloc(C * sizeof(int32_t));
    unsigned char *pred = malloc(1);

    const unsigned char *ptr = wb + 32;
    const unsigned char *end = wb + nw;
    Node **forest = malloc(n_trees * sizeof(Node*));
    int32_t *tree_sizes = malloc(n_trees * sizeof(int32_t));

    for (int t = 0; t < n_trees; t++) {
        if (ptr + 4 > end) { fprintf(stderr, "truncated weights\n"); return 3; }
        int32_t n_nodes = *(int32_t*)ptr;
        ptr += 4;
        if (ptr + n_nodes * 56 > end) { fprintf(stderr, "truncated weights\n"); return 3; }
        forest[t] = (Node*)ptr;
        tree_sizes[t] = n_nodes;
        ptr += n_nodes * 56;
    }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(votes, 0, C * sizeof(int32_t));
        for (int t = 0; t < n_trees; t++) {
            int32_t node_idx = 0;
            while (1) {
                Node *node = &forest[t][node_idx];
                if (node->feature == -1) {
                    for (int c = 0; c < C; c++) votes[c] += node->class_counts[c];
                    break;
                }
                if (xi[node->feature] <= node->threshold)
                    node_idx = node->left;
                else
                    node_idx = node->right;
            }
        }
        int best = 0;
        for (int c = 1; c < C; c++) if (votes[c] > votes[best]) best = c;
        *pred = (unsigned char)best;
        put_rec(stdout, pred, 1);
    }
    return 0;
}
```