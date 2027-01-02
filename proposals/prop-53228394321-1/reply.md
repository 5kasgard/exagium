```hypothesis
Family: label-rf (Random Forest). Optdigits 8x8 pixels are low-dimensional ordinal features; random forests handle such tabular data well and are fast at inference with shallow trees. We tune n_trees, max_depth, min_samples_split, max_features on the last 20% of train, then retrain on all data. Expected to beat label-gbdt (0.9791) because RF reduces variance via bagging and captures non-linear interactions without boosting's sequential bias. If dev accuracy ≤ 0.9791 or instructions/item > 50000, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 12345

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


class RandomForest:
    def __init__(self, n_trees=100, max_depth=10, min_samples_split=2, max_features=8, seed=SEED):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.seed = seed
        self.trees = []

    def fit(self, X, y):
        n_samples, n_features = X.shape
        rng_forest = np.random.default_rng(self.seed)
        tree_seeds = rng_forest.integers(0, 2**32, self.n_trees, dtype=np.uint32)
        for t in range(self.n_trees):
            rng_tree = np.random.default_rng(tree_seeds[t])
            idx = rng_tree.integers(0, n_samples, n_samples)
            X_boot = X[idx]
            y_boot = y[idx]
            tree = self._build_tree(X_boot, y_boot, rng_tree, depth=0)
            self.trees.append(tree)

    def _build_tree(self, X, y, rng, depth):
        n_samples = X.shape[0]
        if depth >= self.max_depth or n_samples < self.min_samples_split or len(np.unique(y)) == 1:
            classes, counts = np.unique(y, return_counts=True)
            leaf_class = classes[np.argmax(counts)]
            return [(255, leaf_class, 0, 0)]

        n_features = X.shape[1]
        feature_indices = rng.choice(n_features, self.max_features, replace=False)

        best_gini = 1.0
        best_feature = None
        best_threshold = None
        best_left_mask = None
        best_right_mask = None

        for feat in feature_indices:
            values = np.unique(X[:, feat])
            for i in range(len(values) - 1):
                thr = (values[i] + values[i + 1]) / 2.0
                left_mask = X[:, feat] <= thr
                right_mask = ~left_mask
                if left_mask.sum() == 0 or right_mask.sum() == 0:
                    continue
                n_left = left_mask.sum()
                n_right = right_mask.sum()
                _, counts_left = np.unique(y[left_mask], return_counts=True)
                gini_left = 1.0 - np.sum((counts_left / n_left) ** 2)
                _, counts_right = np.unique(y[right_mask], return_counts=True)
                gini_right = 1.0 - np.sum((counts_right / n_right) ** 2)
                gini = (n_left * gini_left + n_right * gini_right) / n_samples
                if gini < best_gini:
                    best_gini = gini
                    best_feature = feat
                    best_threshold = thr
                    best_left_mask = left_mask
                    best_right_mask = right_mask

        if best_feature is None:
            classes, counts = np.unique(y, return_counts=True)
            leaf_class = classes[np.argmax(counts)]
            return [(255, leaf_class, 0, 0)]

        left_X = X[best_left_mask]
        left_y = y[best_left_mask]
        right_X = X[best_right_mask]
        right_y = y[best_right_mask]

        left_tree = self._build_tree(left_X, left_y, rng, depth + 1)
        right_tree = self._build_tree(right_X, right_y, rng, depth + 1)

        def adjust(nodes, offset):
            adjusted = []
            for node in nodes:
                feat, thr, left, right = node
                if feat == 255:
                    adjusted.append((feat, thr, 0, 0))
                else:
                    adjusted.append((feat, thr, left + offset, right + offset))
            return adjusted

        left_adjusted = adjust(left_tree, 1)
        right_adjusted = adjust(right_tree, 1 + len(left_tree))

        thr_int = int(best_threshold)
        current_node = (best_feature, thr_int, 1, 1 + len(left_tree))
        return [current_node] + left_adjusted + right_adjusted

    def predict(self, X):
        n = X.shape[0]
        votes = np.zeros((n, 10), dtype=np.int32)
        for tree in self.trees:
            for i in range(n):
                node_idx = 0
                while True:
                    feat, thr, left, right = tree[node_idx]
                    if feat == 255:
                        votes[i, thr] += 1
                        break
                    if X[i, feat] <= thr:
                        node_idx = left
                    else:
                        node_idx = right
        return np.argmax(votes, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    n = X.shape[0]
    split = int(0.8 * n)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    param_grid = {
        'n_trees': [50, 100, 150],
        'max_depth': [8, 10, 12],
        'min_samples_split': [2, 5],
        'max_features': [8, 16]
    }
    best_acc = -1.0
    best_params = None
    for n_trees in param_grid['n_trees']:
        for max_depth in param_grid['max_depth']:
            for min_samples_split in param_grid['min_samples_split']:
                for max_features in param_grid['max_features']:
                    rf = RandomForest(n_trees=n_trees, max_depth=max_depth,
                                      min_samples_split=min_samples_split, max_features=max_features, seed=SEED)
                    rf.fit(X_train, y_train)
                    preds = rf.predict(X_tune)
                    acc = np.mean(preds == y_tune)
                    if acc > best_acc:
                        best_acc = acc
                        best_params = (n_trees, max_depth, min_samples_split, max_features)
    print(f"Best tuning accuracy: {best_acc:.4f} with params: {best_params}", file=sys.stderr)

    rf = RandomForest(n_trees=best_params[0], max_depth=best_params[1],
                      min_samples_split=best_params[2], max_features=best_params[3], seed=SEED)
    rf.fit(X, y)

    n_features = X.shape[1]
    n_classes = card["classes"]
    magic = 0x54534652  # 'RFST' little-endian
    header = struct.pack("<5I", magic, rf.n_trees, rf.max_depth, n_features, n_classes)
    out = bytearray(header)
    for tree in rf.trees:
        n_nodes = len(tree)
        out += struct.pack("<I", n_nodes)
        for node in tree:
            out += struct.pack("<BBii", node[0], node[1], node[2], node[3])
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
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
    unsigned char *nodes;  // flat array: feature (u8), threshold (u8), left (i32), right (i32) = 10 bytes per node
} Tree;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0;
    long N = atol(argv[3]);
    unsigned char *weights = slurp(argv[1], &nw);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hdr = (uint32_t *)weights;
    uint32_t magic = hdr[0];
    if (magic != 0x54534652) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t n_trees = hdr[1];
    uint32_t max_depth = hdr[2];
    uint32_t n_features = hdr[3];
    uint32_t n_classes = hdr[4];
    if (n_features != 64 || n_classes != 10) { fprintf(stderr, "unexpected feature/class count\n"); return 3; }

    const unsigned char *ptr = weights + 20;
    long remaining = nw - 20;
    Tree *trees = malloc(n_trees * sizeof(Tree));
    for (uint32_t t = 0; t < n_trees; t++) {
        if (remaining < 4) { fprintf(stderr, "truncated trees\n"); return 3; }
        uint32_t n_nodes = *(uint32_t *)ptr;
        ptr += 4; remaining -= 4;
        size_t nodes_size = n_nodes * 10;
        if (remaining < (long)nodes_size) { fprintf(stderr, "truncated nodes\n"); return 3; }
        trees[t].n_nodes = n_nodes;
        trees[t].nodes = malloc(nodes_size);
        memcpy(trees[t].nodes, ptr, nodes_size);
        ptr += nodes_size;
        remaining -= nodes_size;
    }

    long pos = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != n_features) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, n_features); return 3; }

        int votes[10] = {0};
        for (uint32_t t = 0; t < n_trees; t++) {
            int node_idx = 0;
            while (1) {
                unsigned char *node = trees[t].nodes + node_idx * 10;
                uint8_t feature = node[0];
                uint8_t threshold = node[1];
                int32_t left = *(int32_t *)(node + 2);
                int32_t right = *(int32_t *)(node + 6);
                if (feature == 255) {
                    votes[threshold]++;
                    break;
                }
                uint8_t feat_val = xi[feature];
                if (feat_val <= threshold) node_idx = left;
                else node_idx = right;
            }
        }
        int best_class = 0;
        for (int c = 1; c < 10; c++) if (votes[c] > votes[best_class]) best_class = c;
        unsigned char out_byte = (unsigned char)best_class;
        put_rec(stdout, &out_byte, 1);
    }

    for (uint32_t t = 0; t < n_trees; t++) free(trees[t].nodes);
    free(trees);
    free(weights);
    if (x) free(x);
    return 0;
}
```