```hypothesis
Family: label-dtree (single deterministic decision tree).
Why: The Adult dataset contains non-linear feature interactions (e.g., capital-gain/loss, education-occupation) that a linear model cannot capture. A CART tree with max depth 8–10, trained on the raw 255-bin ordinal and categorical indices, should exceed label-linear’s 0.8524 accuracy while keeping inference at O(depth) ≈ 10 steps per item (well below label-linear’s cost).
Failure signal: dev accuracy ≤ 0.8524 or instructions/item ≥ 1000 (label-linear is 719 Ir/item).
```

```python
"""label-dtree: single decision tree for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid searched on the tuning split (last 20% of train.in)
MAX_DEPTH_GRID = [5, 6, 7, 8, 9, 10]
MIN_LEAF_GRID = [1, 5, 10, 20, 50]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini(y):
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

class TreeBuilder:
    def __init__(self, X, y, types, max_depth, min_leaf):
        self.X = X
        self.y = y
        self.types = types          # list of "ordinal" or "categorical"
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.n_features = X.shape[1]
        # Node storage (pre-order)
        self.feat = []      # -1 for leaf
        self.split_type = []# 0: <= threshold, 1: == category
        self.thresh = []    # threshold or category
        self.left = []      # child index
        self.right = []     # child index
        self.leaf_class = []# class for leaf, -1 otherwise

    def build(self, idxs, depth):
        n = len(idxs)
        # Stopping criteria
        if depth >= self.max_depth or n < self.min_leaf:
            return self._make_leaf(idxs)
        # Pure node?
        if np.all(self.y[idxs] == self.y[idxs[0]]):
            return self._make_leaf(idxs)

        best_gini = 1.0
        best_feat = -1
        best_type = -1
        best_val = -1
        best_left_idxs = None
        best_right_idxs = None

        for f in range(self.n_features):
            vals = self.X[idxs, f]
            uniq = np.unique(vals)
            if self.types[f] == "ordinal":
                # Try thresholds between consecutive unique values
                for t in uniq[:-1]:
                    left_mask = vals <= t
                    right_mask = ~left_mask
                    if not np.any(left_mask) or not np.any(right_mask):
                        continue
                    left_idxs = idxs[left_mask]
                    right_idxs = idxs[right_mask]
                    wg = (len(left_idxs) * gini(self.y[left_idxs]) +
                          len(right_idxs) * gini(self.y[right_idxs])) / n
                    if wg < best_gini - 1e-12:
                        best_gini = wg
                        best_feat = f
                        best_type = 0
                        best_val = t
                        best_left_idxs = left_idxs
                        best_right_idxs = right_idxs
            else:  # categorical: try each category present
                for cat in uniq:
                    left_mask = vals == cat
                    right_mask = ~left_mask
                    if not np.any(left_mask) or not np.any(right_mask):
                        continue
                    left_idxs = idxs[left_mask]
                    right_idxs = idxs[right_mask]
                    wg = (len(left_idxs) * gini(self.y[left_idxs]) +
                          len(right_idxs) * gini(self.y[right_idxs])) / n
                    if wg < best_gini - 1e-12:
                        best_gini = wg
                        best_feat = f
                        best_type = 1
                        best_val = cat
                        best_left_idxs = left_idxs
                        best_right_idxs = right_idxs

        if best_feat == -1:  # no valid split found
            return self._make_leaf(idxs)

        # Create internal node
        node_idx = len(self.feat)
        self.feat.append(best_feat)
        self.split_type.append(best_type)
        self.thresh.append(best_val)
        self.left.append(-1)   # placeholder
        self.right.append(-1)
        self.leaf_class.append(-1)

        left_child = self.build(best_left_idxs, depth + 1)
        right_child = self.build(best_right_idxs, depth + 1)
        self.left[node_idx] = left_child
        self.right[node_idx] = right_child
        return node_idx

    def _make_leaf(self, idxs):
        # Majority class, tie -> smallest class
        classes, counts = np.unique(self.y[idxs], return_counts=True)
        cls = classes[np.argmax(counts)]
        node_idx = len(self.feat)
        self.feat.append(-1)
        self.split_type.append(-1)
        self.thresh.append(-1)
        self.left.append(-1)
        self.right.append(-1)
        self.leaf_class.append(int(cls))
        return node_idx

    def to_bytes(self):
        # Header: magic, d, C, num_nodes
        num_nodes = len(self.feat)
        header = struct.pack("<4i", 0x44545245, self.n_features, 2, num_nodes)
        # Nodes: each 6 int32 (feat, split_type, thresh, left, right, leaf_class)
        node_data = bytearray()
        for i in range(num_nodes):
            node_data += struct.pack("<6i",
                                     self.feat[i],
                                     self.split_type[i],
                                     self.thresh[i],
                                     self.left[i],
                                     self.right[i],
                                     self.leaf_class[i])
        return header + node_data


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    types = card["input"]["types"]
    n = X.shape[0]

    # Tuning split: last 20% in file order
    split = int(0.8 * n)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    best_acc = -1.0
    best_params = None
    best_tree = None

    for max_depth in MAX_DEPTH_GRID:
        for min_leaf in MIN_LEAF_GRID:
            builder = TreeBuilder(X_train, y_train, types, max_depth, min_leaf)
            builder.build(np.arange(len(X_train)), 0)
            # Evaluate on tuning set
            correct = 0
            for i in range(len(X_tune)):
                node = 0
                while builder.feat[node] != -1:
                    f = builder.feat[node]
                    val = X_tune[i, f]
                    if builder.split_type[node] == 0:
                        node = builder.left[node] if val <= builder.thresh[node] else builder.right[node]
                    else:
                        node = builder.left[node] if val == builder.thresh[node] else builder.right[node]
                if builder.leaf_class[node] == y_tune[i]:
                    correct += 1
            acc = correct / len(X_tune)
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_leaf)
                best_tree = builder

    # Retrain on full data with best params
    builder = TreeBuilder(X, y, types, *best_params)
    builder.build(np.arange(n), 0)

    with open(sys.argv[4], "wb") as f:
        f.write(builder.to_bytes())

if __name__ == "__main__":
    main()
```

```c
/* label-dtree inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (one per feature). Output: 1 byte class (0/1). */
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
    int32_t feat;         // -1 for leaf
    int32_t split_type;   // 0: <=, 1: ==
    int32_t thresh;       // threshold or category
    int32_t left;         // left child index
    int32_t right;        // right child index
    int32_t leaf_class;   // valid if feat == -1
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x44545245) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], num_nodes = hd[3];
    if (d != 14 || C != 2 || num_nodes <= 0) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + (long)num_nodes * 24; // 6 int32 per node
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    Node *nodes = (Node *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int node = 0;
        while (nodes[node].feat != -1) {
            int f = nodes[node].feat;
            uint8_t val = xi[f];
            if (nodes[node].split_type == 0) {
                node = (val <= nodes[node].thresh) ? nodes[node].left : nodes[node].right;
            } else {
                node = (val == nodes[node].thresh) ? nodes[node].left : nodes[node].right;
            }
        }
        unsigned char pred = (unsigned char)nodes[node].leaf_class;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```