```hypothesis
A shallow decision tree (max depth 4) captures non-linear feature interactions in the Adult dataset,
improving over logistic regression while keeping inference extremely fast (a few integer comparisons per sample).
We treat all 14 input bytes as ordinal (0–255) and split on ≤ threshold.
Hyperparameters (max_depth, min_samples_leaf) are tuned on the last 20% of train.in.
If dev accuracy does not exceed 0.8524 (label-linear) or inference cost exceeds ~1500 Ir/item, the approach fails.
```
```python
"""Decision-tree family for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Trains a binary decision tree (max_depth ≤ 5) using Gini impurity on raw byte values.
Exports a compact pre-order node array for fast inference."""
import json, math, struct, sys

import numpy as np

SEED = 1
TUNE_FRAC = 0.2  # last 20% for tuning
MAX_DEPTH_OPTS = [3, 4, 5]
MIN_LEAF_OPTS = [5, 10, 20]


def read_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


class Node:
    __slots__ = ("is_leaf", "feature", "threshold", "label", "left", "right")
    def __init__(self, is_leaf, feature=0, threshold=0, label=0, left=-1, right=-1):
        self.is_leaf = is_leaf
        self.feature = feature
        self.threshold = threshold
        self.label = label
        self.left = left
        self.right = right


def gini(y):
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)


def best_split(X, y, feature_types, min_leaf):
    n, d = X.shape
    best_gain = -1.0
    best_feat = -1
    best_thr = 0
    parent_gini = gini(y)
    for j in range(d):
        vals = X[:, j]
        # try all possible thresholds (0..254) for ≤ split
        # we can skip thresholds that don't change the split
        uniq = np.unique(vals)
        if len(uniq) <= 1:
            continue
        # candidate thresholds are midpoints between sorted unique values
        # but since values are integers 0..255, we can use each unique value as threshold
        # (split is vals <= thr)
        for thr in uniq[:-1]:  # last value would put all in left
            left_mask = vals <= thr
            right_mask = ~left_mask
            if left_mask.sum() < min_leaf or right_mask.sum() < min_leaf:
                continue
            n_left = left_mask.sum()
            n_right = right_mask.sum()
            gain = parent_gini - (n_left * gini(y[left_mask]) + n_right * gini(y[right_mask])) / n
            if gain > best_gain:
                best_gain = gain
                best_feat = j
                best_thr = thr
    return best_feat, best_thr, best_gain


def build_tree(X, y, feature_types, max_depth, min_leaf, depth=0):
    # stopping criteria
    if depth >= max_depth or len(y) < 2 * min_leaf or gini(y) == 0.0:
        label = int(np.bincount(y).argmax())
        return Node(True, label=label)
    feat, thr, gain = best_split(X, y, feature_types, min_leaf)
    if gain <= 0:
        label = int(np.bincount(y).argmax())
        return Node(True, label=label)
    left_mask = X[:, feat] <= thr
    right_mask = ~left_mask
    left = build_tree(X[left_mask], y[left_mask], feature_types, max_depth, min_leaf, depth + 1)
    right = build_tree(X[right_mask], y[right_mask], feature_types, max_depth, min_leaf, depth + 1)
    return Node(False, feature=feat, threshold=thr, left=left, right=right)


def flatten_tree(root):
    """Pre-order traversal to list of nodes with child indices."""
    nodes = []
    def dfs(node):
        idx = len(nodes)
        if node.is_leaf:
            nodes.append((1, 0, 0, node.label, -1, -1))
        else:
            # placeholder for children indices
            nodes.append((0, node.feature, node.threshold, 0, -1, -1))
            left_idx = dfs(node.left)
            right_idx = dfs(node.right)
            nodes[idx] = (0, node.feature, node.threshold, 0, left_idx, right_idx)
        return idx
    dfs(root)
    return nodes


def evaluate(tree_nodes, X):
    """Predict using flattened tree (for tuning)."""
    preds = np.zeros(len(X), dtype=np.int64)
    for i, x in enumerate(X):
        idx = 0
        while True:
            is_leaf, feat, thr, label, left, right = tree_nodes[idx]
            if is_leaf:
                preds[i] = label
                break
            if x[feat] <= thr:
                idx = left
            else:
                idx = right
    return preds


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(read_records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in read_records(sys.argv[3])], dtype=np.int64)
    feature_types = card["input"]["types"]
    n = len(y)
    # split tuning set (last 20% in file order)
    tune_start = int(n * (1 - TUNE_FRAC))
    X_train, y_train = X[:tune_start], y[:tune_start]
    X_tune, y_tune = X[tune_start:], y[tune_start:]

    best_acc = -1.0
    best_params = None
    best_tree = None
    for max_depth in MAX_DEPTH_OPTS:
        for min_leaf in MIN_LEAF_OPTS:
            tree = build_tree(X_train, y_train, feature_types, max_depth, min_leaf)
            nodes = flatten_tree(tree)
            pred = evaluate(nodes, X_tune)
            acc = (pred == y_tune).mean()
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_leaf)
                best_tree = tree

    # retrain on full data with best params
    max_depth, min_leaf = best_params
    final_tree = build_tree(X, y, feature_types, max_depth, min_leaf)
    nodes = flatten_tree(final_tree)

    # serialize: magic, d, C, num_nodes, then each node (1+1+1+1+4+4 = 12 bytes)
    # node: is_leaf (uint8), feature (uint8), threshold (uint8), label (uint8), left (int32), right (int32)
    d = card["input"]["bytes"]
    C = card["classes"]
    num_nodes = len(nodes)
    out = struct.pack("<4i", 0x44545245, d, C, num_nodes)  # magic 'DTRE'
    for is_leaf, feat, thr, label, left, right in nodes:
        out += struct.pack("<BBBBii", is_leaf, feat, thr, label, left, right)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Decision-tree inference for label-dtree family.
 * ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index). */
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
    uint8_t is_leaf;
    uint8_t feature;
    uint8_t threshold;
    uint8_t label;
    int32_t left;
    int32_t right;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x44545245) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], C = hdr[2], num_nodes = hdr[3];
    if (d <= 0 || C <= 0 || C > 256 || num_nodes <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    size_t expected = 16 + (size_t)num_nodes * 12;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node *)(wb + 16);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int idx = 0;
        while (1) {
            Node *nd = &nodes[idx];
            if (nd->is_leaf) {
                put_rec(stdout, &nd->label, 1);
                break;
            }
            if (xi[nd->feature] <= nd->threshold) idx = nd->left;
            else idx = nd->right;
        }
    }
    return 0;
}
```