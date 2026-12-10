```hypothesis
Family: label-rf (Random Forest). Optdigits is a classic tabular dataset where random forests historically reach ~98% accuracy with few trees and shallow depth. The 64 ordinal features (0-16) split cleanly on axis-aligned thresholds, and bagging reduces variance without the sequential dependency of GBDT. Inference is embarrassingly parallel per tree but here runs sequentially; with 15 trees of depth ≤10 it should stay well below label-linear's 416 ns/item while beating its 96.1% accuracy. Failure: dev accuracy ≤ 0.9613 or instr/item ≥ 5059.
```
```python
"""Random Forest for label tasks with fixed-size byte items.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic 0x52465354, n_trees, n_features, n_classes, then per tree:
  n_nodes (uint32), then n_nodes * (feature:uint32, threshold:uint32, left:uint32, right:uint32).
Leaf nodes have feature=0xFFFFFFFF, threshold=class_label (0..9), left=right=0.
Hyperparameters chosen on last 20% of train.in (file order), then retrain on all train."""
import json, math, struct, sys, os

import numpy as np

SEED = 1
# Hyperparameter grid for tuning split
GRID = {
    "n_trees": [10, 15, 20],
    "max_depth": [8, 10, 12],
    "min_samples_leaf": [1, 2, 4],
    "max_features_frac": [0.5, 0.7, 1.0],  # fraction of features per split
}

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class DecisionTree:
    def __init__(self, max_depth, min_samples_leaf, max_features, n_classes, rng):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.n_classes = n_classes
        self.rng = rng
        self.nodes = []  # list of (feature, threshold, left, right)

    def _gini(self, y):
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        p = counts / len(y)
        return 1.0 - np.sum(p * p)

    def _best_split(self, X, y, feat_idx):
        best_gini = 1.0
        best_thr = None
        # thresholds are midpoints between sorted unique values
        vals = np.unique(X[:, feat_idx])
        if len(vals) <= 1:
            return None, None
        thresholds = (vals[:-1] + vals[1:]) * 0.5
        for thr in thresholds:
            left = X[:, feat_idx] <= thr
            right = ~left
            if left.sum() < self.min_samples_leaf or right.sum() < self.min_samples_leaf:
                continue
            gini = (left.sum() * self._gini(y[left]) + right.sum() * self._gini(y[right])) / len(y)
            if gini < best_gini:
                best_gini = gini
                best_thr = thr
        return best_thr, best_gini

    def _build(self, X, y, depth):
        # stopping criteria
        if depth >= self.max_depth or len(y) < 2 * self.min_samples_leaf or self._gini(y) == 0.0:
            # leaf: majority class (smallest index on tie)
            cls = np.argmax(np.bincount(y, minlength=self.n_classes))
            self.nodes.append((0xFFFFFFFF, cls, 0, 0))
            return len(self.nodes) - 1

        # random feature subset
        n_feats = X.shape[1]
        n_sub = max(1, int(self.max_features * n_feats))
        feats = self.rng.choice(n_feats, size=n_sub, replace=False)

        best_feat, best_thr, best_gini = None, None, 1.0
        for f in feats:
            thr, gini = self._best_split(X, y, f)
            if thr is not None and gini < best_gini:
                best_gini, best_feat, best_thr = gini, f, thr

        if best_feat is None:
            cls = np.argmax(np.bincount(y, minlength=self.n_classes))
            self.nodes.append((0xFFFFFFFF, cls, 0, 0))
            return len(self.nodes) - 1

        left_mask = X[:, best_feat] <= best_thr
        right_mask = ~left_mask
        left_idx = self._build(X[left_mask], y[left_mask], depth + 1)
        right_idx = self._build(X[right_mask], y[right_mask], depth + 1)
        self.nodes.append((best_feat, best_thr, left_idx, right_idx))
        return len(self.nodes) - 1

    def fit(self, X, y):
        self.nodes = []
        self._build(X, y, 0)

    def predict_one(self, x):
        node_idx = 0
        while True:
            feat, thr, left, right = self.nodes[node_idx]
            if feat == 0xFFFFFFFF:
                return thr
            node_idx = left if x[feat] <= thr else right

class RandomForest:
    def __init__(self, n_trees, max_depth, min_samples_leaf, max_features_frac, n_classes, rng):
        self.n_trees = n_trees
        self.trees = []
        for i in range(n_trees):
            tree_rng = np.random.default_rng(rng.integers(2**32))
            tree = DecisionTree(max_depth, min_samples_leaf,
                                max_features_frac, n_classes, tree_rng)
            self.trees.append(tree)

    def fit(self, X, y):
        n = len(y)
        for tree in self.trees:
            # bootstrap sample
            idx = tree.rng.integers(0, n, n)
            tree.fit(X[idx], y[idx])

    def predict(self, X):
        # majority vote across trees
        preds = np.zeros((len(X), self.n_trees), dtype=np.int64)
        for t, tree in enumerate(self.trees):
            for i, x in enumerate(X):
                preds[i, t] = tree.predict_one(x)
        # majority vote with tie-break to smallest class
        out = np.zeros(len(X), dtype=np.int64)
        for i in range(len(X)):
            counts = np.bincount(preds[i], minlength=self.trees[0].n_classes)
            out[i] = np.argmax(counts)
        return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]

    # Tuning split: last 20% in file order
    split = int(0.8 * n)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    best_acc = -1.0
    best_params = None
    base_rng = np.random.default_rng(SEED)

    for n_trees in GRID["n_trees"]:
        for max_depth in GRID["max_depth"]:
            for min_leaf in GRID["min_samples_leaf"]:
                for mf_frac in GRID["max_features_frac"]:
                    rf = RandomForest(n_trees, max_depth, min_leaf, mf_frac, C, base_rng)
                    rf.fit(X_train, y_train)
                    pred = rf.predict(X_val)
                    acc = (pred == y_val).mean()
                    if acc > best_acc:
                        best_acc = acc
                        best_params = (n_trees, max_depth, min_leaf, mf_frac)
                        print(f"Tuning: n_trees={n_trees}, depth={max_depth}, leaf={min_leaf}, mf={mf_frac} -> acc={acc:.4f}", file=sys.stderr)

    print(f"Best params: {best_params}, val_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on all data
    n_trees, max_depth, min_leaf, mf_frac = best_params
    rf = RandomForest(n_trees, max_depth, min_leaf, mf_frac, C, np.random.default_rng(SEED))
    rf.fit(X, y)

    # Serialize weights.bin
    # Header: magic, n_trees, n_features, n_classes
    out = struct.pack("<4I", 0x52465354, n_trees, d, C)
    for tree in rf.trees:
        nodes = tree.nodes
        out += struct.pack("<I", len(nodes))
        for feat, thr, left, right in nodes:
            if feat == 0xFFFFFFFF:
                # leaf: threshold holds class label
                out += struct.pack("<4I", 0xFFFFFFFF, thr, 0, 0)
            else:
                out += struct.pack("<4I", feat, int(thr), left, right)

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Random Forest inference for label tasks: ./infer weights.bin in.rec N
 * Input record: 4-byte LE length + d bytes (d=64). Output record: 4-byte LE length + 1 byte class. */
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

typedef struct { uint32_t feat, thr, left, right; } Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x52465354) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t n_trees = hdr[1], d = hdr[2], C = hdr[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad n_classes\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char *pred = malloc(N);
    uint32_t *counts = malloc(C * sizeof(uint32_t));

    const uint8_t *ptr = wb + 16;
    const uint8_t *end = wb + nw;
    Node **trees = malloc(n_trees * sizeof(Node *));
    uint32_t *tree_sizes = malloc(n_trees * sizeof(uint32_t));

    for (uint32_t t = 0; t < n_trees; t++) {
        if (ptr + 4 > end) { fprintf(stderr, "truncated weights\n"); return 3; }
        uint32_t n_nodes = *(uint32_t *)ptr; ptr += 4;
        if (ptr + n_nodes * 16 > end) { fprintf(stderr, "truncated weights\n"); return 3; }
        trees[t] = (Node *)ptr;
        tree_sizes[t] = n_nodes;
        ptr += n_nodes * 16;
    }
    if (ptr != end) { fprintf(stderr, "extra bytes in weights\n"); return 3; }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        memset(counts, 0, C * sizeof(uint32_t));
        for (uint32_t t = 0; t < n_trees; t++) {
            uint32_t node = 0;
            while (1) {
                Node nd = trees[t][node];
                if (nd.feat == 0xFFFFFFFF) {
                    counts[nd.thr]++;
                    break;
                }
                node = (xi[nd.feat] <= nd.thr) ? nd.left : nd.right;
            }
        }
        unsigned char best = 0;
        for (uint32_t c = 1; c < C; c++)
            if (counts[c] > counts[best]) best = c;
        pred[i] = best;
        put_rec(stdout, &pred[i], 1);
    }
    return 0;
}
```