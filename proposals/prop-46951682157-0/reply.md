```hypothesis
Family: label-dt (decision tree). Decision trees capture non-linear pixel interactions that linear models miss, and are extremely fast at inference (O(depth) per sample). We tune max_depth, min_samples_split, min_samples_leaf on the last 20% of train.in, then retrain on all data. If dev accuracy does not exceed label-linear's 0.9613 or inference cost (instructions/item) is higher than label-linear's 5058, the hypothesis fails.
```

```python
"""Decision tree family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Exports a binary tree:
magic 0x44544C31, num_nodes (int32), then per node:
  feature (int32, -1 for leaf), threshold (float32), left (int32), right (int32), class (int32)."""
import json, math, struct, sys

import numpy as np

SEED = 1
TUNE_FRAC = 0.2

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

def best_split(X, y, indices, min_samples_leaf):
    n, d = X.shape
    best_gini = 1.0
    best_feat = -1
    best_thresh = 0.0
    for feat in range(d):
        vals = X[indices, feat]
        uniq = np.unique(vals)
        if len(uniq) <= 1:
            continue
        # thresholds are midpoints between consecutive unique values
        threshs = (uniq[:-1] + uniq[1:]) / 2.0
        for thresh in threshs:
            left_mask = vals <= thresh
            right_mask = ~left_mask
            if left_mask.sum() < min_samples_leaf or right_mask.sum() < min_samples_leaf:
                continue
            left_y = y[indices[left_mask]]
            right_y = y[indices[right_mask]]
            w_left = len(left_y) / len(indices)
            w_right = len(right_y) / len(indices)
            g = w_left * gini(left_y) + w_right * gini(right_y)
            if g < best_gini:
                best_gini = g
                best_feat = feat
                best_thresh = thresh
    return best_feat, best_thresh, best_gini

class DecisionTree:
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.nodes = []  # list of dicts

    def fit(self, X, y):
        self.n_classes = len(np.unique(y))
        self.nodes = []
        self._build(0, np.arange(len(y)), X, y, depth=0)

    def _build(self, node_idx, indices, X, y, depth):
        # Ensure nodes list has space
        while len(self.nodes) <= node_idx:
            self.nodes.append(None)

        # Stopping criteria
        if (self.max_depth is not None and depth >= self.max_depth) or \
           len(indices) < self.min_samples_split or \
           gini(y[indices]) == 0.0:
            # leaf
            leaf_class = np.bincount(y[indices]).argmax()
            self.nodes[node_idx] = {"feature": -1, "threshold": 0.0,
                                    "left": 0, "right": 0, "class": int(leaf_class)}
            return

        feat, thresh, _ = best_split(X, y, indices, self.min_samples_leaf)
        if feat == -1:
            leaf_class = np.bincount(y[indices]).argmax()
            self.nodes[node_idx] = {"feature": -1, "threshold": 0.0,
                                    "left": 0, "right": 0, "class": int(leaf_class)}
            return

        left_mask = X[indices, feat] <= thresh
        right_mask = ~left_mask
        left_indices = indices[left_mask]
        right_indices = indices[right_mask]

        left_idx = len(self.nodes)
        right_idx = left_idx + 1  # we will allocate sequentially? Actually we need to know size of left subtree.
        # Instead, we build left subtree first, then right subtree starts after left subtree.
        # We'll use a recursive function that returns the next free index.
        # Let's change approach: build recursively and return next index.
        pass

    # We'll implement a more straightforward recursive builder that returns the next available index.

# Let's restart the tree building with a simpler recursive function that returns (node_index, next_free_index).

def build_tree(indices, X, y, depth, max_depth, min_samples_split, min_samples_leaf, nodes):
    # nodes is a list we append to
    node_idx = len(nodes)
    nodes.append(None)  # placeholder

    # Stopping criteria
    if (max_depth is not None and depth >= max_depth) or \
       len(indices) < min_samples_split or \
       gini(y[indices]) == 0.0:
        leaf_class = np.bincount(y[indices]).argmax()
        nodes[node_idx] = {"feature": -1, "threshold": 0.0,
                           "left": 0, "right": 0, "class": int(leaf_class)}
        return node_idx, node_idx + 1

    feat, thresh, _ = best_split(X, y, indices, min_samples_leaf)
    if feat == -1:
        leaf_class = np.bincount(y[indices]).argmax()
        nodes[node_idx] = {"feature": -1, "threshold": 0.0,
                           "left": 0, "right": 0, "class": int(leaf_class)}
        return node_idx, node_idx + 1

    left_mask = X[indices, feat] <= thresh
    right_mask = ~left_mask
    left_indices = indices[left_mask]
    right_indices = indices[right_mask]

    # Build left subtree
    left_idx, next_free = build_tree(left_indices, X, y, depth+1, max_depth,
                                     min_samples_split, min_samples_leaf, nodes)
    # Build right subtree
    right_idx, next_free = build_tree(right_indices, X, y, depth+1, max_depth,
                                      min_samples_split, min_samples_leaf, nodes)

    nodes[node_idx] = {"feature": feat, "threshold": float(thresh),
                       "left": left_idx, "right": right_idx, "class": 0}
    return node_idx, next_free

def train_tree(X, y, max_depth, min_samples_split, min_samples_leaf):
    nodes = []
    root_idx, _ = build_tree(np.arange(len(y)), X, y, 0, max_depth,
                             min_samples_split, min_samples_leaf, nodes)
    return nodes

def evaluate_tree(nodes, X, y):
    n = X.shape[0]
    correct = 0
    for i in range(n):
        node_idx = 0
        while True:
            node = nodes[node_idx]
            if node["feature"] == -1:
                pred = node["class"]
                break
            if X[i, node["feature"]] <= node["threshold"]:
                node_idx = node["left"]
            else:
                node_idx = node["right"]
        if pred == y[i]:
            correct += 1
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    tune_size = int(n * TUNE_FRAC)
    train_X, train_y = X[:-tune_size], y[:-tune_size]
    tune_X, tune_y = X[-tune_size:], y[-tune_size:]

    # Hyperparameter grid
    best_acc = -1.0
    best_params = None
    for max_depth in [5, 10, 15, 20, None]:
        for min_samples_split in [2, 5, 10]:
            for min_samples_leaf in [1, 2, 4]:
                nodes = train_tree(train_X, train_y, max_depth, min_samples_split, min_samples_leaf)
                acc = evaluate_tree(nodes, tune_X, tune_y)
                if acc > best_acc or (acc == best_acc and (best_params is None or max_depth is not None and (best_params[0] is None or max_depth < best_params[0]))):
                    best_acc = acc
                    best_params = (max_depth, min_samples_split, min_samples_leaf)

    # Retrain on full data
    final_nodes = train_tree(X, y, *best_params)

    # Serialize
    magic = 0x44544C31  # "DTL1"
    num_nodes = len(final_nodes)
    # Each node: feature (int32), threshold (float32), left (int32), right (int32), class (int32)
    out = struct.pack("<2i", magic, num_nodes)
    for node in final_nodes:
        out += struct.pack("<ifiii", node["feature"], node["threshold"],
                           node["left"], node["right"], node["class"])
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Decision tree inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the class index. */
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
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (int32_t)wb[3] << 24;
    int32_t num_nodes = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    if (magic != 0x44544C31 || num_nodes <= 0) { fprintf(stderr, "bad weights\n"); return 3; }
    long expected = 8 + (long)num_nodes * 20; /* 4+4+4+4+4 bytes per node */
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    int32_t *feature = malloc(num_nodes * sizeof(int32_t));
    float *threshold = malloc(num_nodes * sizeof(float));
    int32_t *left = malloc(num_nodes * sizeof(int32_t));
    int32_t *right = malloc(num_nodes * sizeof(int32_t));
    int32_t *cls = malloc(num_nodes * sizeof(int32_t));

    unsigned char *p = wb + 8;
    for (int i = 0; i < num_nodes; i++) {
        feature[i] = p[0] | p[1] << 8 | p[2] << 16 | (int32_t)p[3] << 24; p += 4;
        threshold[i] = *(float*)p; p += 4;
        left[i] = p[0] | p[1] << 8 | p[2] << 16 | (int32_t)p[3] << 24; p += 4;
        right[i] = p[0] | p[1] << 8 | p[2] << 16 | (int32_t)p[3] << 24; p += 4;
        cls[i] = p[0] | p[1] << 8 | p[2] << 16 | (int32_t)p[3] << 24; p += 4;
    }
    free(wb);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        int node_idx = 0;
        while (1) {
            if (feature[node_idx] == -1) {
                out_byte = (unsigned char)cls[node_idx];
                break;
            }
            int feat = feature[node_idx];
            float thresh = threshold[node_idx];
            if (xi[feat] <= thresh) node_idx = left[node_idx];
            else node_idx = right[node_idx];
        }
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```