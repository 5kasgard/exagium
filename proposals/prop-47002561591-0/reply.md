```hypothesis
A single CART decision tree with tuned max_depth, min_samples_leaf, and min_samples_split should capture non-linear pixel interactions in the 8x8 optdigits data, beating the linear model's 0.9613 accuracy while keeping inference fast (simple tree traversal). If dev accuracy does not exceed ~0.965, the added complexity over label-linear is not justified.
```

```python
"""Decision tree (CART) for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Hyperparameters chosen on last 20% of train.in,
then trained on all train. Exports tree as flat arrays."""
import json, math, struct, sys

import numpy as np

SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class DecisionTree:
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.n_classes = None
        # node arrays (will be filled in fit)
        self.feature = []      # int32, -1 for leaf
        self.threshold = []    # float32
        self.left = []         # int32
        self.right = []        # int32
        self.is_leaf = []      # uint8
        self.leaf_class = []   # uint8

    def _gini(self, y):
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        p = counts / len(y)
        return 1.0 - np.sum(p * p)

    def _best_split(self, X, y):
        n_samples, n_features = X.shape
        best_gini = 1.0
        best_feature = -1
        best_threshold = 0.0
        parent_gini = self._gini(y)
        for feat in range(n_features):
            vals = X[:, feat]
            # possible thresholds: midpoints between unique sorted values
            uniq = np.unique(vals)
            if len(uniq) <= 1:
                continue
            thresholds = (uniq[:-1] + uniq[1:]) / 2.0
            for thresh in thresholds:
                left_mask = vals <= thresh
                right_mask = ~left_mask
                if left_mask.sum() < self.min_samples_leaf or right_mask.sum() < self.min_samples_leaf:
                    continue
                n_left = left_mask.sum()
                n_right = right_mask.sum()
                gini_left = self._gini(y[left_mask])
                gini_right = self._gini(y[right_mask])
                gini = (n_left * gini_left + n_right * gini_right) / n_samples
                if gini < best_gini:
                    best_gini = gini
                    best_feature = feat
                    best_threshold = thresh
        if best_feature == -1 or best_gini >= parent_gini - 1e-12:
            return -1, 0.0
        return best_feature, float(best_threshold)

    def _build(self, X, y, depth):
        node_idx = len(self.feature)
        # initialize arrays for this node
        self.feature.append(-1)
        self.threshold.append(0.0)
        self.left.append(-1)
        self.right.append(-1)
        self.is_leaf.append(0)
        self.leaf_class.append(0)

        # stopping criteria
        if (self.max_depth is not None and depth >= self.max_depth) or \
           len(y) < self.min_samples_split or \
           len(np.unique(y)) == 1:
            self.is_leaf[node_idx] = 1
            self.leaf_class[node_idx] = np.bincount(y).argmax()
            return node_idx

        feat, thresh = self._best_split(X, y)
        if feat == -1:
            self.is_leaf[node_idx] = 1
            self.leaf_class[node_idx] = np.bincount(y).argmax()
            return node_idx

        self.feature[node_idx] = feat
        self.threshold[node_idx] = thresh
        left_mask = X[:, feat] <= thresh
        right_mask = ~left_mask
        left_idx = self._build(X[left_mask], y[left_mask], depth + 1)
        right_idx = self._build(X[right_mask], y[right_mask], depth + 1)
        self.left[node_idx] = left_idx
        self.right[node_idx] = right_idx
        return node_idx

    def fit(self, X, y):
        self.n_classes = len(np.unique(y))
        self._build(X, y, 0)

    def predict_one(self, x):
        node = 0
        while not self.is_leaf[node]:
            if x[self.feature[node]] <= self.threshold[node]:
                node = self.left[node]
            else:
                node = self.right[node]
        return self.leaf_class[node]

    def predict(self, X):
        return np.array([self.predict_one(x) for x in X])

    def save(self, path):
        n_nodes = len(self.feature)
        magic = 0x54524545  # "TREE"
        with open(path, "wb") as f:
            f.write(struct.pack("<II", magic, n_nodes))
            # feature (int32)
            f.write(np.array(self.feature, dtype=np.int32).tobytes())
            # threshold (float32)
            f.write(np.array(self.threshold, dtype=np.float32).tobytes())
            # left (int32)
            f.write(np.array(self.left, dtype=np.int32).tobytes())
            # right (int32)
            f.write(np.array(self.right, dtype=np.int32).tobytes())
            # is_leaf (uint8)
            f.write(np.array(self.is_leaf, dtype=np.uint8).tobytes())
            # leaf_class (uint8)
            f.write(np.array(self.leaf_class, dtype=np.uint8).tobytes())

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # split: last 20% for tuning
    split = int(0.8 * n)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # hyperparameter grid
    best_acc = -1.0
    best_params = {}
    for max_depth in [5, 10, 15, 20, None]:
        for min_samples_split in [2, 5, 10]:
            for min_samples_leaf in [1, 2, 5, 10]:
                tree = DecisionTree(max_depth=max_depth,
                                    min_samples_split=min_samples_split,
                                    min_samples_leaf=min_samples_leaf)
                tree.fit(X_train, y_train)
                pred = tree.predict(X_val)
                acc = (pred == y_val).mean()
                if acc > best_acc:
                    best_acc = acc
                    best_params = {"max_depth": max_depth,
                                   "min_samples_split": min_samples_split,
                                   "min_samples_leaf": min_samples_leaf}

    # retrain on full data with best params
    final_tree = DecisionTree(**best_params)
    final_tree.fit(X, y)
    final_tree.save(sys.argv[4])

if __name__ == "__main__":
    np.random.seed(SEED)
    main()
```

```c
/* Decision tree inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the predicted class.
 * Weights format: magic(0x54524545), n_nodes, then arrays:
 *   int32 feature[n_nodes], float32 threshold[n_nodes],
 *   int32 left[n_nodes], int32 right[n_nodes],
 *   uint8 is_leaf[n_nodes], uint8 leaf_class[n_nodes]. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    uint32_t n_nodes = wb[4] | wb[5] << 8 | wb[6] << 16 | (uint32_t)wb[7] << 24;
    if (magic != 0x54524545) { fprintf(stderr, "bad magic\n"); return 3; }
    long expected = 8 + (long)n_nodes * (4+4+4+4+1+1);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const int32_t *feature = (const int32_t *)(wb + 8);
    const float *threshold = (const float *)(feature + n_nodes);
    const int32_t *left = (const int32_t *)(threshold + n_nodes);
    const int32_t *right = (const int32_t *)(left + n_nodes);
    const uint8_t *is_leaf = (const uint8_t *)(right + n_nodes);
    const uint8_t *leaf_class = is_leaf + n_nodes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        int node = 0;
        while (!is_leaf[node]) {
            int feat = feature[node];
            float thresh = threshold[node];
            float val = (float)xi[feat];
            node = (val <= thresh) ? left[node] : right[node];
        }
        unsigned char out = leaf_class[node];
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```