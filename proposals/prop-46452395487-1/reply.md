```hypothesis
A decision tree family (label-dtree) should beat linear accuracy on optdigits because pixel-count features are ordinal and the decision boundaries are largely axis-aligned. A tree can capture non-linear interactions (e.g., "pixel (3,4) > 5 AND pixel (5,5) < 2") that a linear model cannot, while inference remains extremely fast (a few integer comparisons per item). If it fails to beat linear accuracy, it would show that the task requires smoother decision boundaries or that the tree overfits without careful regularization.
```

```python
"""Decision tree family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Chooses max_depth and min_samples_leaf on the last 20% of train.in,
then trains on all train. Exports a binary tree: magic 0x44545245 ('DTRE'), num_nodes, d, C,
then per node: int32 feature_index (-1 for leaf), threshold, left_child, right_child, class_label."""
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

class Node:
    __slots__ = ("feature", "threshold", "left", "right", "label", "index")
    def __init__(self):
        self.feature = -1
        self.threshold = 0
        self.left = None
        self.right = None
        self.label = -1
        self.index = -1

def gini(y):
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, feature_indices, rng):
    best_gain = -1.0
    best_feat = -1
    best_thresh = 0
    parent_gini = gini(y)
    n = len(y)
    for f in feature_indices:
        vals = X[:, f]
        unique = np.unique(vals)
        if len(unique) <= 1:
            continue
        # thresholds are midpoints between unique values? For integer features, split on <= v
        # We'll try each unique value as threshold (split <= v vs > v)
        for v in unique[:-1]:  # last value would put all in left
            left_mask = vals <= v
            right_mask = ~left_mask
            if left_mask.sum() == 0 or right_mask.sum() == 0:
                continue
            gain = parent_gini - (left_mask.sum() * gini(y[left_mask]) + right_mask.sum() * gini(y[right_mask])) / n
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_feat = f
                best_thresh = v
            elif abs(gain - best_gain) < 1e-12:
                # deterministic tie-break: smaller feature index, then smaller threshold
                if f < best_feat or (f == best_feat and v < best_thresh):
                    best_feat = f
                    best_thresh = v
    return best_feat, best_thresh, best_gain

def build_tree(X, y, depth, max_depth, min_samples_leaf, feature_indices, rng, node_counter):
    node = Node()
    node.index = node_counter[0]
    node_counter[0] += 1
    # stopping criteria
    if depth >= max_depth or len(y) < 2 * min_samples_leaf or gini(y) == 0.0:
        # make leaf
        node.feature = -1
        # majority class (smallest label on tie)
        labels, counts = np.unique(y, return_counts=True)
        node.label = labels[np.argmax(counts)]  # argmax returns first max
        return node
    feat, thresh, gain = best_split(X, y, feature_indices, rng)
    if feat == -1 or gain <= 1e-12:
        node.feature = -1
        labels, counts = np.unique(y, return_counts=True)
        node.label = labels[np.argmax(counts)]
        return node
    node.feature = feat
    node.threshold = thresh
    left_mask = X[:, feat] <= thresh
    right_mask = ~left_mask
    node.left = build_tree(X[left_mask], y[left_mask], depth + 1, max_depth, min_samples_leaf, feature_indices, rng, node_counter)
    node.right = build_tree(X[right_mask], y[right_mask], depth + 1, max_depth, min_samples_leaf, feature_indices, rng, node_counter)
    return node

def flatten_tree(root, nodes_list):
    if root is None:
        return
    nodes_list.append(root)
    flatten_tree(root.left, nodes_list)
    flatten_tree(root.right, nodes_list)

def predict_tree(root, x):
    node = root
    while node.feature != -1:
        if x[node.feature] <= node.threshold:
            node = node.left
        else:
            node = node.right
    return node.label

def evaluate_tree(root, X, y):
    correct = 0
    for i in range(len(y)):
        if predict_tree(root, X[i]) == y[i]:
            correct += 1
    return correct / len(y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(y)
    rng = np.random.default_rng(SEED)

    # tuning split: last 20%
    split = int(0.8 * n)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    feature_indices = np.arange(d)
    # hyperparameter grid
    max_depths = [5, 10, 15, 20, 25, 30]
    min_samples_leaf_vals = [1, 2, 5, 10]
    best_acc = -1.0
    best_params = (10, 1)
    for max_depth in max_depths:
        for min_samples_leaf in min_samples_leaf_vals:
            node_counter = [0]
            root = build_tree(X_train, y_train, 0, max_depth, min_samples_leaf, feature_indices, rng, node_counter)
            acc = evaluate_tree(root, X_tune, y_tune)
            if acc > best_acc + 1e-12:
                best_acc = acc
                best_params = (max_depth, min_samples_leaf)
            elif abs(acc - best_acc) < 1e-12:
                # prefer simpler model: smaller max_depth, then smaller min_samples_leaf
                if max_depth < best_params[0] or (max_depth == best_params[0] and min_samples_leaf < best_params[1]):
                    best_params = (max_depth, min_samples_leaf)

    # train on full data
    node_counter = [0]
    root = build_tree(X, y, 0, best_params[0], best_params[1], feature_indices, rng, node_counter)
    # flatten to list in pre-order (root, left, right)
    nodes_list = []
    flatten_tree(root, nodes_list)
    # assign indices according to flatten order
    for i, node in enumerate(nodes_list):
        node.index = i
    num_nodes = len(nodes_list)

    # serialize
    # header: magic, num_nodes, d, C
    out = struct.pack("<4I", 0x44545245, num_nodes, d, C)
    for node in nodes_list:
        feat = node.feature
        thresh = node.threshold
        left = node.left.index if node.left else -1
        right = node.right.index if node.right else -1
        label = node.label if node.feature == -1 else -1
        out += struct.pack("<5i", feat, thresh, left, right, label)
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

typedef struct {
    int32_t feature;
    int32_t threshold;
    int32_t left;
    int32_t right;
    int32_t label;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wbuf;
    if (hdr[0] != 0x44545245) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t num_nodes = hdr[1];
    int d = hdr[2];
    int C = hdr[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    size_t expected = 16 + (size_t)num_nodes * sizeof(Node);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node *)(wbuf + 16);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int node_idx = 0;
        while (1) {
            Node *nd = &nodes[node_idx];
            if (nd->feature == -1) {
                unsigned char cls = (unsigned char)nd->label;
                put_rec(stdout, &cls, 1);
                break;
            }
            unsigned char val = xi[nd->feature];
            if (val <= (unsigned char)nd->threshold) {
                node_idx = nd->left;
            } else {
                node_idx = nd->right;
            }
        }
    }
    return 0;
}
```