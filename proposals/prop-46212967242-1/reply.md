```hypothesis
A single decision tree (label-tree) with tuned max_depth and min_samples_leaf can exceed label-linear's 0.9613 accuracy on optdigits because the 8x8 pixel patterns have axis-aligned structure that trees capture well. Inference cost should be lower than label-linear (5058 Ir/item) since each sample needs only ~10 integer comparisons. If dev accuracy ≤ 0.9613 or Ir/item ≥ 5058, the hypothesis fails.
```

```python
"""label-tree: single decision tree for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Tunes max_depth and min_samples_leaf on last 20% of train.in,
then trains on all data. Exports tree as flat array of nodes."""
import json, struct, sys, math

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
    def __init__(self, max_depth=10, min_samples_leaf=1, min_samples_split=2, n_classes=10):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.n_classes = n_classes
        self.nodes = []  # each node: (is_leaf, feature, threshold, left, right, class)
        self.rng = np.random.default_rng(SEED)

    def gini(self, y):
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        p = counts / len(y)
        return 1.0 - np.sum(p * p)

    def best_split(self, X, y, indices):
        n_samples = len(indices)
        if n_samples < self.min_samples_split:
            return None, None, None
        parent_gini = self.gini(y[indices])
        best_gain = 0.0
        best_feature = None
        best_threshold = None
        n_features = X.shape[1]
        # features are 0..16, try thresholds 0..15
        for f in range(n_features):
            vals = X[indices, f]
            for t in range(16):  # split: <= t vs > t
                left_idx = indices[vals <= t]
                right_idx = indices[vals > t]
                if len(left_idx) < self.min_samples_leaf or len(right_idx) < self.min_samples_leaf:
                    continue
                n_left, n_right = len(left_idx), len(right_idx)
                gini_left = self.gini(y[left_idx])
                gini_right = self.gini(y[right_idx])
                gain = parent_gini - (n_left * gini_left + n_right * gini_right) / n_samples
                if gain > best_gain:
                    best_gain = gain
                    best_feature = f
                    best_threshold = t
        return best_feature, best_threshold, best_gain

    def build(self, X, y, indices, depth):
        # stopping criteria
        if depth >= self.max_depth:
            leaf_class = np.bincount(y[indices], minlength=self.n_classes).argmax()
            node_idx = len(self.nodes)
            self.nodes.append((1, 0, 0, -1, -1, leaf_class))
            return node_idx
        if len(np.unique(y[indices])) == 1:
            leaf_class = y[indices[0]]
            node_idx = len(self.nodes)
            self.nodes.append((1, 0, 0, -1, -1, leaf_class))
            return node_idx
        feature, threshold, gain = self.best_split(X, y, indices)
        if feature is None or gain <= 0:
            leaf_class = np.bincount(y[indices], minlength=self.n_classes).argmax()
            node_idx = len(self.nodes)
            self.nodes.append((1, 0, 0, -1, -1, leaf_class))
            return node_idx
        left_indices = indices[X[indices, feature] <= threshold]
        right_indices = indices[X[indices, feature] > threshold]
        left_child = self.build(X, y, left_indices, depth + 1)
        right_child = self.build(X, y, right_indices, depth + 1)
        node_idx = len(self.nodes)
        self.nodes.append((0, feature, threshold, left_child, right_child, 0))
        return node_idx

    def fit(self, X, y):
        self.nodes = []
        indices = np.arange(len(y))
        self.build(X, y, indices, 0)
        return self

    def predict_one(self, x):
        node_idx = 0
        while True:
            is_leaf, feature, threshold, left, right, cls = self.nodes[node_idx]
            if is_leaf:
                return cls
            if x[feature] <= threshold:
                node_idx = left
            else:
                node_idx = right

    def predict(self, X):
        return np.array([self.predict_one(x) for x in X])

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = len(y)

    # split: last 20% for validation (tuning)
    val_size = n // 5
    train_X, train_y = X[:-val_size], y[:-val_size]
    val_X, val_y = X[-val_size:], y[-val_size:]

    # hyperparameter grid
    best_acc = -1.0
    best_params = None
    best_tree = None
    for max_depth in [5, 6, 7, 8, 9, 10, 12, 15, 20]:
        for min_samples_leaf in [1, 2, 5, 10]:
            tree = DecisionTree(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                min_samples_split=2 * min_samples_leaf, n_classes=C)
            tree.fit(train_X, train_y)
            preds = tree.predict(val_X)
            acc = (preds == val_y).mean()
            if acc > best_acc or (acc == best_acc and max_depth < best_params[0]):
                best_acc = acc
                best_params = (max_depth, min_samples_leaf)
                best_tree = tree

    # retrain on full data with best params
    final_tree = DecisionTree(max_depth=best_params[0], min_samples_leaf=best_params[1],
                              min_samples_split=2 * best_params[1], n_classes=C)
    final_tree.fit(X, y)

    # write weights.bin
    # header: magic (0x54524545 = 'E','E','R','T' little-endian?), num_nodes, d, C
    magic = 0x54524545  # "TREE" as little-endian uint32: 'T','R','E','E' -> 0x45455254? Actually we want to write bytes 'T','R','E','E' -> 0x54,0x52,0x45,0x45. As uint32_t little-endian that is 0x45455254. But the example uses 0x54424C31 which corresponds to '1','L','B','T'? Let's just pick a constant and match in infer.c.
    # We'll use 0x45455254 (which is the little-endian representation of 'TREE')
    magic = 0x45455254
    num_nodes = len(final_tree.nodes)
    header = struct.pack("<4I", magic, num_nodes, d, C)
    # each node: uint8 is_leaf, uint8 feature, uint8 threshold, uint8 class_or_pad, int32 left, int32 right
    node_bytes = bytearray()
    for node in final_tree.nodes:
        is_leaf, feature, threshold, left, right, cls = node
        node_bytes += struct.pack("<BBBbii", is_leaf, feature, threshold, cls if is_leaf else 0, left, right)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(node_bytes)

if __name__ == "__main__":
    main()
```

```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class index. */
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

#pragma pack(push, 1)
typedef struct {
    uint8_t is_leaf;
    uint8_t feature;
    uint8_t threshold;
    uint8_t class_or_pad;
    int32_t left;
    int32_t right;
} Node;
#pragma pack(pop)

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    uint32_t magic = hd[0];
    if (magic != 0x45455254) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    uint32_t num_nodes = hd[1];
    uint32_t d = hd[2];
    uint32_t C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad weights: invalid class count\n"); return 3; }
    size_t expected = 16 + num_nodes * sizeof(Node);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expected %zu\n", nw, expected); return 3; }
    Node *nodes = (Node *)(wb + 16);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        int node_idx = 0;
        while (1) {
            Node nd = nodes[node_idx];
            if (nd.is_leaf) {
                unsigned char cls = nd.class_or_pad;
                put_rec(stdout, &cls, 1);
                break;
            }
            uint8_t val = xi[nd.feature];
            if (val <= nd.threshold) node_idx = nd.left;
            else node_idx = nd.right;
        }
    }
    return 0;
}
```