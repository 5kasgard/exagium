```hypothesis
Family: label-rf (Random Forest). Random Forests excel on tabular data like optdigits (64 ordinal pixel counts) and typically surpass linear models. With 20 trees of max depth 10, we target >97% dev accuracy while keeping inference cost well below label-gbdt (~40k Ir/item). Failure: dev accuracy ≤96.5% or inference cost ≥50k Ir/item.
```

```python
"""Random Forest for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Uses bootstrap sampling, sqrt(d) features per split.
Tunes n_trees and max_depth on last 20% of train.in, then retrains on all data.
Weights format: magic 0x52463100, version, n_trees, n_classes, n_features;
per tree: n_nodes, then nodes (leaf: uint8=1 + float32[C] probs; internal: uint8=0 + feature(uint8) + threshold(float32) + left(int32) + right(int32))."""
import json, math, struct, sys

import numpy as np

SEED = 1
TUNE_FRACTION = 0.2

# Hyperparameter grid for tuning
GRID = {
    "n_trees": [10, 20, 30],
    "max_depth": [5, 10, 15],
    "min_samples_split": [2],
    "max_features": ["sqrt"],  # sqrt(n_features)
}

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class DecisionTree:
    def __init__(self, max_depth, min_samples_split, max_features, n_classes, rng):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.n_classes = n_classes
        self.rng = rng
        self.nodes = []  # each node: dict with keys; leaf has 'probs', internal has 'feat', 'thresh', 'left', 'right'

    def _gini(self, y):
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        p = counts / len(y)
        return 1.0 - np.sum(p * p)

    def _best_split(self, X, y, feat_indices):
        best_gini = 1.0
        best_feat = -1
        best_thresh = 0.0
        parent_gini = self._gini(y)
        n_samples = len(y)
        for feat in feat_indices:
            values = X[:, feat]
            # candidate thresholds: midpoints between sorted unique values
            uniq = np.unique(values)
            if len(uniq) <= 1:
                continue
            thresholds = (uniq[:-1] + uniq[1:]) / 2.0
            for thresh in thresholds:
                left_mask = values <= thresh
                right_mask = ~left_mask
                if left_mask.sum() < self.min_samples_split or right_mask.sum() < self.min_samples_split:
                    continue
                gini_left = self._gini(y[left_mask])
                gini_right = self._gini(y[right_mask])
                n_left = left_mask.sum()
                n_right = right_mask.sum()
                weighted_gini = (n_left * gini_left + n_right * gini_right) / n_samples
                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feat = feat
                    best_thresh = thresh
        return best_feat, best_thresh, best_gini < parent_gini

    def _build(self, X, y, depth):
        # Check stopping criteria
        if depth >= self.max_depth or len(y) < self.min_samples_split or len(np.unique(y)) == 1:
            # leaf: compute class probabilities
            counts = np.bincount(y, minlength=self.n_classes)
            probs = counts / len(y)
            self.nodes.append({"leaf": True, "probs": probs.astype(np.float32)})
            return len(self.nodes) - 1

        # Select random subset of features
        n_feats = X.shape[1]
        if self.max_features == "sqrt":
            k = int(math.sqrt(n_feats))
        else:
            k = n_feats
        feat_indices = self.rng.choice(n_feats, size=k, replace=False)

        best_feat, best_thresh, improvement = self._best_split(X, y, feat_indices)
        if not improvement:
            counts = np.bincount(y, minlength=self.n_classes)
            probs = counts / len(y)
            self.nodes.append({"leaf": True, "probs": probs.astype(np.float32)})
            return len(self.nodes) - 1

        left_mask = X[:, best_feat] <= best_thresh
        right_mask = ~left_mask
        left_idx = self._build(X[left_mask], y[left_mask], depth + 1)
        right_idx = self._build(X[right_mask], y[right_mask], depth + 1)

        self.nodes.append({
            "leaf": False,
            "feat": np.uint8(best_feat),
            "thresh": np.float32(best_thresh),
            "left": np.int32(left_idx),
            "right": np.int32(right_idx)
        })
        return len(self.nodes) - 1

    def fit(self, X, y):
        self.nodes = []
        self._build(X, y, 0)
        # root index is last appended (since we build post-order)
        return self.nodes

    def predict_proba(self, x):
        # traverse from root (last node)
        idx = len(self.nodes) - 1
        while True:
            node = self.nodes[idx]
            if node["leaf"]:
                return node["probs"]
            if x[node["feat"]] <= node["thresh"]:
                idx = node["left"]
            else:
                idx = node["right"]

class RandomForest:
    def __init__(self, n_trees, max_depth, min_samples_split, max_features, n_classes, seed):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.n_classes = n_classes
        self.seed = seed
        self.trees = []

    def fit(self, X, y):
        n_samples = X.shape[0]
        self.trees = []
        rng = np.random.default_rng(self.seed)
        for i in range(self.n_trees):
            # bootstrap sample
            tree_seed = int(rng.integers(0, 2**31))
            tree_rng = np.random.default_rng(tree_seed)
            idx = tree_rng.choice(n_samples, size=n_samples, replace=True)
            X_boot, y_boot = X[idx], y[idx]
            tree = DecisionTree(self.max_depth, self.min_samples_split, self.max_features, self.n_classes, tree_rng)
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)
        return self

    def predict_proba(self, X):
        # average probabilities over trees
        probs = np.zeros((X.shape[0], self.n_classes), dtype=np.float32)
        for tree in self.trees:
            for i, x in enumerate(X):
                probs[i] += tree.predict_proba(x)
        probs /= self.n_trees
        return probs

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]

    # Split train into train/tune (last 20% for tuning)
    n = X.shape[0]
    tune_size = int(n * TUNE_FRACTION)
    if tune_size == 0:
        tune_size = 1
    X_train, y_train = X[:-tune_size], y[:-tune_size]
    X_tune, y_tune = X[-tune_size:], y[-tune_size:]

    best_acc = -1.0
    best_params = None
    rng = np.random.default_rng(SEED)

    for n_trees in GRID["n_trees"]:
        for max_depth in GRID["max_depth"]:
            for min_samples_split in GRID["min_samples_split"]:
                for max_features in GRID["max_features"]:
                    rf = RandomForest(n_trees, max_depth, min_samples_split, max_features, C, int(rng.integers(0, 2**31)))
                    rf.fit(X_train, y_train)
                    probs = rf.predict_proba(X_tune)
                    preds = np.argmax(probs, axis=1)
                    acc = np.mean(preds == y_tune)
                    if acc > best_acc:
                        best_acc = acc
                        best_params = (n_trees, max_depth, min_samples_split, max_features)

    # Retrain on full data with best params
    n_trees, max_depth, min_samples_split, max_features = best_params
    rf = RandomForest(n_trees, max_depth, min_samples_split, max_features, C, SEED)
    rf.fit(X, y)

    # Write weights
    # Header: magic, version, n_trees, n_classes, n_features
    header = struct.pack("<5I", 0x52463100, 1, n_trees, C, d)
    out = bytearray(header)
    for tree in rf.trees:
        nodes = tree.nodes
        n_nodes = len(nodes)
        out += struct.pack("<I", n_nodes)
        for node in nodes:
            if node["leaf"]:
                out += b'\x01'  # is_leaf = 1
                out += node["probs"].tobytes()
            else:
                out += b'\x00'  # is_leaf = 0
                out += struct.pack("<Bfii", node["feat"], node["thresh"], node["left"], node["right"])
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Random Forest inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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
    uint8_t is_leaf;
    uint8_t feature;
    float threshold;
    int32_t left;
    int32_t right;
    float *probs;  // only valid if is_leaf, length = n_classes
} Node;

typedef struct {
    Node *nodes;
    int32_t n_nodes;
    int32_t root;  // index of root node (last node)
} Tree;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Parse header
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x52463100) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t version = hdr[1];
    if (version != 1) { fprintf(stderr, "unsupported version\n"); return 3; }
    uint32_t n_trees = hdr[2];
    uint32_t n_classes = hdr[3];
    uint32_t n_features = hdr[4];
    if (n_classes < 1 || n_classes > 256 || n_features == 0) { fprintf(stderr, "bad header values\n"); return 3; }

    const unsigned char *p = wb + 20;
    const unsigned char *end = wb + nw;

    Tree *trees = malloc(n_trees * sizeof(Tree));
    for (uint32_t t = 0; t < n_trees; t++) {
        if (p + 4 > end) { fprintf(stderr, "truncated weights (tree count)\n"); return 3; }
        uint32_t n_nodes = *(uint32_t *)p; p += 4;
        trees[t].n_nodes = n_nodes;
        trees[t].nodes = calloc(n_nodes, sizeof(Node));
        for (uint32_t i = 0; i < n_nodes; i++) {
            if (p >= end) { fprintf(stderr, "truncated weights (node header)\n"); return 3; }
            uint8_t is_leaf = *p++;
            trees[t].nodes[i].is_leaf = is_leaf;
            if (is_leaf) {
                if (p + n_classes * 4 > end) { fprintf(stderr, "truncated weights (leaf probs)\n"); return 3; }
                trees[t].nodes[i].probs = (float *)p;
                p += n_classes * 4;
            } else {
                if (p + 1 + 4 + 4 + 4 > end) { fprintf(stderr, "truncated weights (internal node)\n"); return 3; }
                trees[t].nodes[i].feature = *p++;
                trees[t].nodes[i].threshold = *(float *)p; p += 4;
                trees[t].nodes[i].left = *(int32_t *)p; p += 4;
                trees[t].nodes[i].right = *(int32_t *)p; p += 4;
            }
        }
        trees[t].root = n_nodes - 1;  // root is last node (post-order build)
    }

    float *acc = calloc(n_classes, sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != n_features) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, n_features); return 3; }
        memset(acc, 0, n_classes * sizeof(float));
        for (uint32_t t = 0; t < n_trees; t++) {
            Tree *tree = &trees[t];
            int32_t idx = tree->root;
            while (1) {
                Node *node = &tree->nodes[idx];
                if (node->is_leaf) {
                    for (uint32_t c = 0; c < n_classes; c++) acc[c] += node->probs[c];
                    break;
                }
                if (xi[node->feature] <= node->threshold) idx = node->left;
                else idx = node->right;
            }
        }
        unsigned char best = 0;
        for (uint32_t c = 1; c < n_classes; c++) if (acc[c] > acc[best]) best = c;
        put_rec(stdout, &best, 1);
    }

    // Cleanup (not strictly necessary for short-lived process)
    for (uint32_t t = 0; t < n_trees; t++) free(trees[t].nodes);
    free(trees);
    free(acc);
    free(wb);
    if (x) free(x);
    return 0;
}
```