```hypothesis
We propose a decision tree family (label-tree). Decision trees naturally handle mixed ordinal/categorical features and capture non-linear interactions that a linear model misses. A shallow tree (max depth ≤10) should exceed label-linear's accuracy on this tabular dataset while keeping inference cost very low (only a few integer comparisons per item). If dev accuracy does not beat label-linear (0.8524) or inference cost exceeds label-linear's, the hypothesis fails.
```

```python
"""Decision tree for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Uses CART with Gini impurity.
Hyperparameters (max_depth, min_samples_leaf) chosen on last 20% of train.in (tuning split).
Exported as compact binary: magic, version, n_nodes, n_features; then per-node arrays."""
import json, struct, sys, math

import numpy as np

SEED = 1
MAX_DEPTH_GRID = [5, 6, 7, 8, 9, 10]
MIN_SAMPLES_LEAF_GRID = [1, 5, 10, 20]
TUNE_FRACTION = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class TreeBuilder:
    def __init__(self, feature_types, max_depth, min_samples_leaf, rng):
        self.feature_types = feature_types  # list of "ordinal" or "categorical"
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.rng = rng
        # node storage
        self.feature_idx = []
        self.split_type = []   # 0: ordinal <=, 1: categorical ==
        self.threshold = []
        self.left_child = []
        self.right_child = []
        self.leaf_class = []

    def gini(self, y):
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        p = counts / len(y)
        return 1.0 - np.sum(p * p)

    def best_split(self, X, y):
        n, d = X.shape
        parent_gini = self.gini(y)
        best_gain = 0.0
        best_feat = -1
        best_type = -1
        best_thresh = -1
        for j in range(d):
            vals = X[:, j]
            if self.feature_types[j] == "ordinal":
                uniq = np.unique(vals)
                if len(uniq) <= 1:
                    continue
                # thresholds are midpoints between consecutive unique values
                for t in uniq[:-1]:
                    left_mask = vals <= t
                    right_mask = ~left_mask
                    if left_mask.sum() < self.min_samples_leaf or right_mask.sum() < self.min_samples_leaf:
                        continue
                    n_left = left_mask.sum()
                    n_right = right_mask.sum()
                    gain = parent_gini - (n_left/n)*self.gini(y[left_mask]) - (n_right/n)*self.gini(y[right_mask])
                    if gain > best_gain + 1e-12:
                        best_gain = gain
                        best_feat = j
                        best_type = 0
                        best_thresh = t
                    elif abs(gain - best_gain) < 1e-12:
                        # deterministic tie-break: lower feature index, then lower threshold
                        if j < best_feat or (j == best_feat and t < best_thresh):
                            best_feat = j
                            best_type = 0
                            best_thresh = t
            else:  # categorical
                uniq = np.unique(vals)
                if len(uniq) <= 1:
                    continue
                for v in uniq:
                    left_mask = vals == v
                    right_mask = ~left_mask
                    if left_mask.sum() < self.min_samples_leaf or right_mask.sum() < self.min_samples_leaf:
                        continue
                    n_left = left_mask.sum()
                    n_right = right_mask.sum()
                    gain = parent_gini - (n_left/n)*self.gini(y[left_mask]) - (n_right/n)*self.gini(y[right_mask])
                    if gain > best_gain + 1e-12:
                        best_gain = gain
                        best_feat = j
                        best_type = 1
                        best_thresh = v
                    elif abs(gain - best_gain) < 1e-12:
                        if j < best_feat or (j == best_feat and v < best_thresh):
                            best_feat = j
                            best_type = 1
                            best_thresh = v
        return best_feat, best_type, best_thresh, best_gain

    def build(self, X, y, depth=0):
        n = len(y)
        # stopping criteria
        if depth == self.max_depth or n < self.min_samples_leaf or len(np.unique(y)) == 1:
            leaf_cls = np.bincount(y).argmax()
            idx = len(self.leaf_class)
            self.feature_idx.append(255)   # dummy
            self.split_type.append(255)
            self.threshold.append(255)
            self.left_child.append(-1)
            self.right_child.append(-1)
            self.leaf_class.append(leaf_cls)
            return idx

        feat, stype, thresh, gain = self.best_split(X, y)
        if gain <= 1e-12 or feat == -1:
            leaf_cls = np.bincount(y).argmax()
            idx = len(self.leaf_class)
            self.feature_idx.append(255)
            self.split_type.append(255)
            self.threshold.append(255)
            self.left_child.append(-1)
            self.right_child.append(-1)
            self.leaf_class.append(leaf_cls)
            return idx

        if stype == 0:
            left_mask = X[:, feat] <= thresh
        else:
            left_mask = X[:, feat] == thresh
        right_mask = ~left_mask

        left_idx = self.build(X[left_mask], y[left_mask], depth+1)
        right_idx = self.build(X[right_mask], y[right_mask], depth+1)

        idx = len(self.leaf_class)
        self.feature_idx.append(feat)
        self.split_type.append(stype)
        self.threshold.append(thresh)
        self.left_child.append(left_idx)
        self.right_child.append(right_idx)
        self.leaf_class.append(255)  # dummy for internal nodes
        return idx

    def to_arrays(self):
        return (np.array(self.feature_idx, dtype=np.uint8),
                np.array(self.split_type, dtype=np.uint8),
                np.array(self.threshold, dtype=np.uint8),
                np.array(self.left_child, dtype=np.int32),
                np.array(self.right_child, dtype=np.int32),
                np.array(self.leaf_class, dtype=np.uint8))

def evaluate(tree_arrays, X, y):
    feat_idx, split_type, thresh, left, right, leaf = tree_arrays
    n = X.shape[0]
    correct = 0
    for i in range(n):
        node = 0
        while left[node] != -1:
            f = feat_idx[node]
            v = X[i, f]
            if split_type[node] == 0:
                node = left[node] if v <= thresh[node] else right[node]
            else:
                node = left[node] if v == thresh[node] else right[node]
        if leaf[node] == y[i]:
            correct += 1
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    feature_types = card["input"]["types"]
    n = X.shape[0]

    # split into train and tune (last 20% in file order)
    tune_size = int(n * TUNE_FRACTION)
    train_X, train_y = X[:-tune_size], y[:-tune_size]
    tune_X, tune_y = X[-tune_size:], y[-tune_size:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_arrays = None

    for max_depth in MAX_DEPTH_GRID:
        for min_samples_leaf in MIN_SAMPLES_LEAF_GRID:
            builder = TreeBuilder(feature_types, max_depth, min_samples_leaf, rng)
            builder.build(train_X, train_y)
            arrays = builder.to_arrays()
            acc = evaluate(arrays, tune_X, tune_y)
            if acc > best_acc + 1e-12:
                best_acc = acc
                best_params = (max_depth, min_samples_leaf)
                best_arrays = arrays
            elif abs(acc - best_acc) < 1e-12:
                # prefer simpler model (smaller depth, then larger min_samples_leaf)
                if max_depth < best_params[0] or (max_depth == best_params[0] and min_samples_leaf > best_params[1]):
                    best_params = (max_depth, min_samples_leaf)
                    best_arrays = arrays

    # retrain on full data with best params
    builder = TreeBuilder(feature_types, best_params[0], best_params[1], rng)
    builder.build(X, y)
    final_arrays = builder.to_arrays()

    # serialize
    magic = 0x54524545  # 'TREE'
    version = 1
    n_nodes = len(final_arrays[0])
    n_features = card["input"]["bytes"]
    header = struct.pack("<IIII", magic, version, n_nodes, n_features)
    body = b"".join(arr.tobytes() for arr in final_arrays)
    with open(sys.argv[4], "wb") as f:
        f.write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* Decision tree inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class index. */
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
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)w;
    if (hd[0] != 0x54524545) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    uint32_t version = hd[1];
    if (version != 1) { fprintf(stderr, "bad weights: unknown version %u\n", version); return 3; }
    uint32_t n_nodes = hd[2];
    uint32_t n_features = hd[3];
    if (n_features != 14) { fprintf(stderr, "bad weights: expected 14 features, got %u\n", n_features); return 3; }

    /* expected size: 16 header + n_nodes*(1+1+1+4+4+1) = 16 + n_nodes*12 */
    long expected = 16 + (long)n_nodes * 12;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const uint8_t *feat_idx = (const uint8_t *)(w + 16);
    const uint8_t *split_type = feat_idx + n_nodes;
    const uint8_t *threshold = split_type + n_nodes;
    const int32_t *left_child = (const int32_t *)(threshold + n_nodes);
    const int32_t *right_child = left_child + n_nodes;
    const uint8_t *leaf_class = (const uint8_t *)(right_child + n_nodes);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != n_features) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, n_features); return 3; }
        int node = 0;
        while (left_child[node] != -1) {
            int f = feat_idx[node];
            uint8_t v = xi[f];
            if (split_type[node] == 0) {          // ordinal <=
                node = (v <= threshold[node]) ? left_child[node] : right_child[node];
            } else {                              // categorical ==
                node = (v == threshold[node]) ? left_child[node] : right_child[node];
            }
        }
        unsigned char out = leaf_class[node];
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```