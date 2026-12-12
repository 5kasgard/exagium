```hypothesis
Family: label-rf (random forest). Random forests excel on tabular data like optdigits (64 ordinal pixels) by capturing pixel interactions via axis-aligned splits. They are fast at inference (tree traversal), deterministic with fixed seeds, and complement neural/tree baselines. We tune n_trees, max_depth, min_samples_leaf on the last 20% of train.in, then train on all data. Success: dev accuracy > 0.9613 (label-linear) with Ir/item < 20000. Failure: accuracy ≤ 0.9613 or cost exceeds label-mlp16.
```
```python
"""Random forest for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: int32 magic 0x52464C31, d, C, T, max_depth; then per tree:
  int32 n_nodes; for each node: int32 feature, float32 threshold, int32 left, int32 right.
  Leaf: feature=-1, threshold=0, left=class (0..C-1), right=0.
"""
import json, math, struct, sys

import numpy as np

SEED = 1
TUNE_FRAC = 0.2

# Hyperparameter grid for tuning
GRID = {
    'n_trees': [50, 100, 200],
    'max_depth': [10, 15, 20],
    'min_samples_leaf': [1, 2, 5],
}

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class DecisionTree:
    def __init__(self, max_depth, min_samples_leaf, n_features, rng):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.n_features = n_features
        self.rng = rng
        # tree stored as arrays
        self.features = []   # feature index, -1 for leaf
        self.thresholds = [] # float32 threshold
        self.left = []       # left child index
        self.right = []      # right child index
        self.classes = []    # class for leaf, -1 for internal

    def _gini(self, y):
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        p = counts / len(y)
        return 1.0 - np.sum(p * p)

    def _best_split(self, X, y, feat_indices):
        best_gini = float('inf')
        best_feat = -1
        best_thresh = 0.0
        n_samples = len(y)
        parent_gini = self._gini(y)
        for feat in feat_indices:
            values = X[:, feat]
            # unique sorted values
            uniq = np.unique(values)
            if len(uniq) <= 1:
                continue
            # thresholds midpoints
            threshs = (uniq[:-1] + uniq[1:]) / 2.0
            for thresh in threshs:
                left_mask = values <= thresh
                right_mask = ~left_mask
                n_left = np.sum(left_mask)
                n_right = np.sum(right_mask)
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue
                gini_left = self._gini(y[left_mask])
                gini_right = self._gini(y[right_mask])
                weighted_gini = (n_left * gini_left + n_right * gini_right) / n_samples
                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feat = feat
                    best_thresh = thresh
        return best_feat, best_thresh, best_gini

    def _build(self, X, y, depth, node_idx):
        # check stopping criteria
        if depth >= self.max_depth or len(np.unique(y)) == 1 or len(y) < 2 * self.min_samples_leaf:
            # make leaf
            self.features.append(-1)
            self.thresholds.append(0.0)
            self.left.append(-1)
            self.right.append(-1)
            # majority class (smallest on tie)
            vals, counts = np.unique(y, return_counts=True)
            self.classes.append(int(vals[np.argmax(counts)]))
            return

        # random subset of features
        n_feats = int(math.sqrt(self.n_features))
        if n_feats < 1:
            n_feats = 1
        feat_indices = self.rng.choice(self.n_features, n_feats, replace=False)
        best_feat, best_thresh, best_gini = self._best_split(X, y, feat_indices)
        if best_feat == -1:
            # no good split
            self.features.append(-1)
            self.thresholds.append(0.0)
            self.left.append(-1)
            self.right.append(-1)
            vals, counts = np.unique(y, return_counts=True)
            self.classes.append(int(vals[np.argmax(counts)]))
            return

        # split
        left_mask = X[:, best_feat] <= best_thresh
        right_mask = ~left_mask

        self.features.append(best_feat)
        self.thresholds.append(float(best_thresh))
        left_idx = len(self.features)  # will be index of left child after we append left
        right_idx = left_idx + 1       # placeholder, will update after left subtree built
        self.left.append(left_idx)
        self.right.append(right_idx)
        self.classes.append(-1)

        # build left subtree
        self._build(X[left_mask], y[left_mask], depth + 1, left_idx)
        # after left subtree, right_idx may have shifted? Actually we use list append, so right_idx is fixed as left_idx+1
        # but left subtree may add many nodes, so right_idx should be len(self.features) after left subtree.
        # We'll fix by storing right child index after left subtree is built.
        # Let's restructure: we'll build recursively and return the next available index.
        # Simpler: build tree recursively and return the node index of the root of the subtree.
        # We'll change the approach: build function returns the node index of the created node.
        # But we already started with list append. Let's redo the tree building with a functional style.

    def fit(self, X, y):
        # We'll use a functional recursive builder that returns node index.
        self.features = []
        self.thresholds = []
        self.left = []
        self.right = []
        self.classes = []

        def build(X_sub, y_sub, depth):
            # returns node index
            if depth >= self.max_depth or len(np.unique(y_sub)) == 1 or len(y_sub) < 2 * self.min_samples_leaf:
                node_idx = len(self.features)
                self.features.append(-1)
                self.thresholds.append(0.0)
                self.left.append(-1)
                self.right.append(-1)
                vals, counts = np.unique(y_sub, return_counts=True)
                self.classes.append(int(vals[np.argmax(counts)]))
                return node_idx

            n_feats = int(math.sqrt(self.n_features))
            if n_feats < 1:
                n_feats = 1
            feat_indices = self.rng.choice(self.n_features, n_feats, replace=False)
            best_feat, best_thresh, best_gini = self._best_split(X_sub, y_sub, feat_indices)
            if best_feat == -1:
                node_idx = len(self.features)
                self.features.append(-1)
                self.thresholds.append(0.0)
                self.left.append(-1)
                self.right.append(-1)
                vals, counts = np.unique(y_sub, return_counts=True)
                self.classes.append(int(vals[np.argmax(counts)]))
                return node_idx

            left_mask = X_sub[:, best_feat] <= best_thresh
            right_mask = ~left_mask

            node_idx = len(self.features)
            self.features.append(best_feat)
            self.thresholds.append(float(best_thresh))
            self.left.append(-1)  # placeholder
            self.right.append(-1)
            self.classes.append(-1)

            left_idx = build(X_sub[left_mask], y_sub[left_mask], depth + 1)
            right_idx = build(X_sub[right_mask], y_sub[right_mask], depth + 1)

            self.left[node_idx] = left_idx
            self.right[node_idx] = right_idx
            return node_idx

        build(X, y, 0)

    def predict_one(self, x):
        node = 0
        while True:
            feat = self.features[node]
            if feat == -1:
                return self.classes[node]
            thresh = self.thresholds[node]
            if x[feat] <= thresh:
                node = self.left[node]
            else:
                node = self.right[node]

    def serialize(self):
        # returns bytes: n_nodes (int32), then for each node: feature (int32), threshold (float32), left (int32), right (int32)
        n_nodes = len(self.features)
        buf = struct.pack("<i", n_nodes)
        for i in range(n_nodes):
            feat = self.features[i]
            thresh = self.thresholds[i]
            left = self.left[i]
            right = self.right[i]
            # for leaf, we store class in left, right=0
            if feat == -1:
                buf += struct.pack("<ifii", -1, 0.0, self.classes[i], 0)
            else:
                buf += struct.pack("<ifii", feat, thresh, left, right)
        return buf

def evaluate(trees, X, y):
    correct = 0
    for i in range(len(y)):
        votes = {}
        for tree in trees:
            c = tree.predict_one(X[i])
            votes[c] = votes.get(c, 0) + 1
        pred = max(votes.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        if pred == y[i]:
            correct += 1
    return correct / len(y)

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(y_all)

    # split tuning (last 20%)
    tune_size = int(n * TUNE_FRAC)
    train_size = n - tune_size
    X_train, X_tune = X_all[:train_size], X_all[train_size:]
    y_train, y_tune = y_all[:train_size], y_all[train_size:]

    rng = np.random.default_rng(SEED)

    best_acc = -1.0
    best_params = None
    best_trees = None

    for n_trees in GRID['n_trees']:
        for max_depth in GRID['max_depth']:
            for min_samples_leaf in GRID['min_samples_leaf']:
                trees = []
                for t in range(n_trees):
                    # bootstrap sample
                    idx = rng.choice(train_size, train_size, replace=True)
                    X_boot = X_train[idx]
                    y_boot = y_train[idx]
                    tree = DecisionTree(max_depth, min_samples_leaf, d, rng)
                    tree.fit(X_boot, y_boot)
                    trees.append(tree)
                acc = evaluate(trees, X_tune, y_tune)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (n_trees, max_depth, min_samples_leaf)
                    best_trees = trees
    print(f"Best params: {best_params}, tune acc: {best_acc:.4f}", file=sys.stderr)

    # retrain on all data with best params
    n_trees, max_depth, min_samples_leaf = best_params
    trees = []
    for t in range(n_trees):
        idx = rng.choice(n, n, replace=True)
        X_boot = X_all[idx]
        y_boot = y_all[idx]
        tree = DecisionTree(max_depth, min_samples_leaf, d, rng)
        tree.fit(X_boot, y_boot)
        trees.append(tree)

    # serialize
    # header: magic, d, C, T, max_depth
    out = struct.pack("<5i", 0x52464C31, d, C, n_trees, max_depth)
    for tree in trees:
        out += tree.serialize()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Random forest inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the majority class across trees.
 * Format: int32 magic 0x52464C31, d, C, T, max_depth; then T trees each:
 *   int32 n_nodes; then n_nodes * (int32 feature, float32 threshold, int32 left, int32 right).
 *   Leaf: feature=-1, threshold=0, left=class (0..C-1), right=0.
 */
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
    int32_t feature;
    float threshold;
    int32_t left;
    int32_t right;
} Node;

typedef struct {
    int32_t n_nodes;
    Node *nodes;
} Tree;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x52464C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], T = hd[3], max_depth = hd[4];
    if (d <= 0 || C <= 0 || T <= 0) { fprintf(stderr, "bad header values\n"); return 3; }

    // parse trees
    const unsigned char *ptr = (const unsigned char *)(hd + 5);
    const unsigned char *end = (const unsigned char *)hd + nw;
    Tree *trees = malloc(T * sizeof(Tree));
    for (int t = 0; t < T; t++) {
        if (ptr + 4 > end) { fprintf(stderr, "truncated weights (tree count)\n"); return 3; }
        int32_t n_nodes = *(const int32_t *)ptr; ptr += 4;
        if (n_nodes <= 0) { fprintf(stderr, "bad n_nodes\n"); return 3; }
        if (ptr + (long)n_nodes * 16 > end) { fprintf(stderr, "truncated weights (nodes)\n"); return 3; }
        trees[t].n_nodes = n_nodes;
        trees[t].nodes = (Node *)ptr;
        ptr += (long)n_nodes * 16;
    }
    if (ptr != end) { fprintf(stderr, "extra bytes in weights\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best_class;
    int *votes = malloc(C * sizeof(int));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // zero votes
        for (int c = 0; c < C; c++) votes[c] = 0;
        // each tree
        for (int t = 0; t < T; t++) {
            const Tree *tree = &trees[t];
            int node_idx = 0;
            while (1) {
                const Node *node = &tree->nodes[node_idx];
                if (node->feature == -1) {
                    // leaf
                    int cls = node->left;
                    if (cls < 0 || cls >= C) { fprintf(stderr, "invalid class %d\n", cls); return 3; }
                    votes[cls]++;
                    break;
                }
                int feat = node->feature;
                if (feat < 0 || feat >= d) { fprintf(stderr, "invalid feature %d\n", feat); return 3; }
                float val = (float)xi[feat];
                if (val <= node->threshold) {
                    node_idx = node->left;
                } else {
                    node_idx = node->right;
                }
                if (node_idx < 0 || node_idx >= tree->n_nodes) { fprintf(stderr, "invalid child index %d\n", node_idx); return 3; }
            }
        }
        // majority vote (tie -> smallest class)
        best_class = 0;
        int best_votes = votes[0];
        for (int c = 1; c < C; c++) {
            if (votes[c] > best_votes) {
                best_votes = votes[c];
                best_class = c;
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```