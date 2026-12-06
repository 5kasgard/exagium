```hypothesis
Family: label-rf (random forest of small decision trees).
Why: Optdigits pixels have local spatial interactions that linear models miss; shallow trees capture these non-linearities with few parameters. Random forest ensembles reduce variance and are fast at inference (tree traversal). Hyperparameters (trees, depth, features) are tuned on the last 20% of train.in.
Failure signal: Dev accuracy ≤ 0.9613 (label-linear) or inference cost > 2× label-linear.
```

```python
"""label-rf: Random forest for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid for tuning (last 20% of train.in)
GRID = {
    "n_trees": [10, 20, 30],
    "max_depth": [5, 10, 15],
    "min_samples_split": [2, 5],
    "max_features": [8, 16, 32],  # sqrt(64)=8, up to half
}


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def gini_impurity(y, n_classes):
    if len(y) == 0:
        return 0.0
    counts = np.bincount(y, minlength=n_classes)
    probs = counts / len(y)
    return 1.0 - np.sum(probs * probs)


def best_split(X, y, feature_idxs, n_classes, rng):
    best_gain = -1.0
    best_feat = -1
    best_thresh = -1
    parent_gini = gini_impurity(y, n_classes)
    n = len(y)
    for feat in feature_idxs:
        vals = X[:, feat]
        # thresholds are midpoints between unique sorted values (0..16)
        uniq = np.unique(vals)
        if len(uniq) <= 1:
            continue
        threshs = (uniq[:-1] + uniq[1:]) / 2.0
        for t in threshs:
            left = vals <= t
            right = ~left
            if left.sum() == 0 or right.sum() == 0:
                continue
            gini_left = gini_impurity(y[left], n_classes)
            gini_right = gini_impurity(y[right], n_classes)
            gain = parent_gini - (left.sum() * gini_left + right.sum() * gini_right) / n
            if gain > best_gain:
                best_gain = gain
                best_feat = feat
                best_thresh = t
    return best_feat, best_thresh, best_gain


class Node:
    __slots__ = ("feat", "thresh", "left", "right", "counts")
    def __init__(self, feat=-1, thresh=0, left=-1, right=-1, counts=None):
        self.feat = feat
        self.thresh = thresh
        self.left = left
        self.right = right
        self.counts = counts  # float32 array of length n_classes


def build_tree(X, y, depth, max_depth, min_samples_split, max_features, n_classes, rng):
    node = Node()
    n_samples = len(y)
    # stopping criteria
    if depth >= max_depth or n_samples < min_samples_split or len(np.unique(y)) == 1:
        counts = np.bincount(y, minlength=n_classes).astype(np.float32)
        node.counts = counts / counts.sum()
        return node
    # random feature subset
    all_feats = np.arange(X.shape[1])
    rng.shuffle(all_feats)
    feat_subset = all_feats[:max_features]
    feat, thresh, gain = best_split(X, y, feat_subset, n_classes, rng)
    if gain <= 0:
        counts = np.bincount(y, minlength=n_classes).astype(np.float32)
        node.counts = counts / counts.sum()
        return node
    left_mask = X[:, feat] <= thresh
    right_mask = ~left_mask
    node.feat = feat
    node.thresh = thresh
    node.left = build_tree(X[left_mask], y[left_mask], depth+1, max_depth, min_samples_split, max_features, n_classes, rng)
    node.right = build_tree(X[right_mask], y[right_mask], depth+1, max_depth, min_samples_split, max_features, n_classes, rng)
    return node


def flatten_tree(node, nodes_list):
    """Pre-order traversal, returns index of this node in list."""
    idx = len(nodes_list)
    nodes_list.append(node)
    if node.left is not None:  # internal node
        node.left = flatten_tree(node.left, nodes_list)
        node.right = flatten_tree(node.right, nodes_list)
    else:
        node.left = -1
        node.right = -1
    return idx


def evaluate_forest(trees, X):
    """trees: list of (root_idx, nodes_list). X: (n, d). Returns predictions (n,)."""
    n = X.shape[0]
    n_classes = trees[0][1][0].counts.shape[0]
    votes = np.zeros((n, n_classes), dtype=np.float32)
    for root_idx, nodes in trees:
        for i in range(n):
            node_idx = root_idx
            while True:
                node = nodes[node_idx]
                if node.left == -1:
                    votes[i] += node.counts
                    break
                if X[i, node.feat] <= node.thresh:
                    node_idx = node.left
                else:
                    node_idx = node.right
    return np.argmax(votes, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 10

    # Split: last 20% for tuning (file order)
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_trees = None

    # Grid search
    for n_trees in GRID["n_trees"]:
        for max_depth in GRID["max_depth"]:
            for min_samples_split in GRID["min_samples_split"]:
                for max_features in GRID["max_features"]:
                    if max_features > d:
                        continue
                    # Train forest on training split
                    trees = []
                    for t in range(n_trees):
                        # Bootstrap sample
                        idx = rng.integers(0, len(X_train), len(X_train))
                        X_bs, y_bs = X_train[idx], y_train[idx]
                        # Use a derived seed for reproducibility per tree
                        tree_rng = np.random.default_rng(SEED + t + 1000 * n_trees)
                        tree = build_tree(X_bs, y_bs, 0, max_depth, min_samples_split, max_features, C, tree_rng)
                        nodes = []
                        root = flatten_tree(tree, nodes)
                        trees.append((root, nodes))
                    # Evaluate on tuning split
                    preds = evaluate_forest(trees, X_tune)
                    acc = (preds == y_tune).mean()
                    if acc > best_acc:
                        best_acc = acc
                        best_params = (n_trees, max_depth, min_samples_split, max_features)
                        best_trees = trees
    print(f"Best tuning acc: {best_acc:.4f} params: {best_params}", file=sys.stderr)

    # Retrain on full data with best params
    n_trees, max_depth, min_samples_split, max_features = best_params
    trees = []
    for t in range(n_trees):
        idx = rng.integers(0, n, n)
        X_bs, y_bs = X[idx], y[idx]
        tree_rng = np.random.default_rng(SEED + t + 1000 * n_trees)
        tree = build_tree(X_bs, y_bs, 0, max_depth, min_samples_split, max_features, C, tree_rng)
        nodes = []
        root = flatten_tree(tree, nodes)
        trees.append((root, nodes))

    # Serialize weights
    # Header: magic(4), n_trees(4), n_features(4), n_classes(4) = 16 bytes
    # Per tree: node_count(4), then node_count * Node
    # Node: feat(4), thresh(4), left(4), right(4), counts[10](4*10=40) = 56 bytes
    MAGIC = 0x52463031  # 'RF01'
    out = bytearray()
    out += struct.pack("<4I", MAGIC, n_trees, d, C)
    for root_idx, nodes in trees:
        out += struct.pack("<I", len(nodes))
        for node in nodes:
            out += struct.pack("<4i", node.feat, int(node.thresh * 256), node.left, node.right)  # scale threshold to int
            # counts as float32
            out += node.counts.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rf inference: ./infer weights.bin in.rec N
 * Random forest of decision trees. Each tree node: feature index, threshold (scaled *256),
 * left/right child indices (-1 for leaf), class probability counts[10]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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
    int32_t feat;
    int32_t thresh;   // stored as threshold * 256
    int32_t left;
    int32_t right;
    float counts[10];
} Node;

typedef struct {
    int32_t node_count;
    Node *nodes;
} Tree;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x52463031) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t n_trees = hd[1], d = hd[2], C = hd[3];
    if (d != 64 || C != 10) { fprintf(stderr, "bad dims\n"); return 3; }

    // Parse trees
    Tree *trees = malloc(n_trees * sizeof(Tree));
    unsigned char *ptr = wb + 16;
    unsigned char *end = wb + nw;
    for (uint32_t t = 0; t < n_trees; t++) {
        if (ptr + 4 > end) { fprintf(stderr, "truncated tree count\n"); return 3; }
        uint32_t nc = *(uint32_t *)ptr; ptr += 4;
        trees[t].node_count = nc;
        trees[t].nodes = (Node *)ptr;
        ptr += nc * sizeof(Node);
        if (ptr > end) { fprintf(stderr, "truncated tree nodes\n"); return 3; }
    }
    if (ptr != end) { fprintf(stderr, "extra bytes in weights\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        memset(acc, 0, C * sizeof(float));
        for (uint32_t t = 0; t < n_trees; t++) {
            int32_t idx = 0;
            Node *nodes = trees[t].nodes;
            while (1) {
                Node *nd = &nodes[idx];
                if (nd->left == -1) { // leaf
                    for (int c = 0; c < C; c++) acc[c] += nd->counts[c];
                    break;
                }
                // threshold stored as int32 = thresh * 256
                // feature value is 0..16, compare scaled
                int32_t val = xi[nd->feat] * 256;
                if (val <= nd->thresh) idx = nd->left;
                else idx = nd->right;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```