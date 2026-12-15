```hypothesis
Family: label-tree (single CART decision tree). Optdigits' 8x8 ordinal pixels have spatial interactions that a depth-limited axis-aligned tree captures non-linearly. Inference is O(depth) comparisons (~10-15), far cheaper than label-linear's 64*W multiply-adds. If dev accuracy ≤ 0.9613 or Ir/item ≥ 5058, the hypothesis fails.
```
```python
"""label-tree: single CART decision tree for ordinal byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Tunes max_depth, min_samples_leaf on last 20% of train,
then trains on all train. Exports tree as flat array: magic, n_nodes, n_classes; then per node:
uint8 is_leaf, uint8 class_or_feature, uint8 threshold, int32 left, int32 right (leaf: class in class_or_feature)."""
import json, math, struct, sys

import numpy as np

SEED = 1
TUNE_FRAC = 0.2
PARAM_GRID = {
    'max_depth': [5, 8, 12, 16, 20, 24],
    'min_samples_leaf': [1, 2, 5, 10],
}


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


def best_split(X, y, min_samples_leaf):
    n, d = X.shape
    best_gain = -1.0
    best_feat = -1
    best_thresh = -1
    parent_gini = gini(y)
    for feat in range(d):
        vals = np.unique(X[:, feat])
        if len(vals) <= 1:
            continue
        # thresholds are midpoints between consecutive unique values, but since values are integers 0..16,
        # we can use integer thresholds t where split is X[:,feat] <= t, t in vals[:-1]
        for t in vals[:-1]:
            mask = X[:, feat] <= t
            n_left = np.sum(mask)
            n_right = n - n_left
            if n_left < min_samples_leaf or n_right < min_samples_leaf:
                continue
            gain = parent_gini - (n_left / n) * gini(y[mask]) - (n_right / n) * gini(y[~mask])
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_feat = feat
                best_thresh = int(t)
            elif abs(gain - best_gain) < 1e-12:
                # deterministic tie-break: smaller feature, then smaller threshold
                if feat < best_feat or (feat == best_feat and t < best_thresh):
                    best_feat = feat
                    best_thresh = int(t)
    return best_feat, best_thresh, best_gain


class Node:
    __slots__ = ('feat', 'thresh', 'left', 'right', 'cls', 'is_leaf')
    def __init__(self, feat=-1, thresh=-1, left=None, right=None, cls=-1, is_leaf=False):
        self.feat = feat
        self.thresh = thresh
        self.left = left
        self.right = right
        self.cls = cls
        self.is_leaf = is_leaf


def build_tree(X, y, depth, max_depth, min_samples_leaf):
    # stopping criteria
    if depth >= max_depth or len(y) < 2 * min_samples_leaf:
        cls = int(np.bincount(y).argmax())
        return Node(cls=cls, is_leaf=True)
    if np.all(y == y[0]):
        return Node(cls=int(y[0]), is_leaf=True)
    feat, thresh, gain = best_split(X, y, min_samples_leaf)
    if feat == -1 or gain <= 1e-12:
        cls = int(np.bincount(y).argmax())
        return Node(cls=cls, is_leaf=True)
    mask = X[:, feat] <= thresh
    left = build_tree(X[mask], y[mask], depth + 1, max_depth, min_samples_leaf)
    right = build_tree(X[~mask], y[~mask], depth + 1, max_depth, min_samples_leaf)
    return Node(feat=feat, thresh=thresh, left=left, right=right)


def flatten_tree(root):
    """BFS flatten: returns list of dicts with keys is_leaf, class_or_feature, threshold, left, right"""
    nodes = []
    queue = [(root, 0)]  # (node, index_in_array)
    # We'll build array by assigning indices as we go
    # First pass to assign indices
    idx_map = {}
    order = []
    q = [root]
    while q:
        node = q.pop(0)
        idx_map[id(node)] = len(order)
        order.append(node)
        if not node.is_leaf:
            q.append(node.left)
            q.append(node.right)
    # Now build flat list
    flat = []
    for node in order:
        if node.is_leaf:
            flat.append((1, node.cls, 0, -1, -1))
        else:
            left_idx = idx_map[id(node.left)]
            right_idx = idx_map[id(node.right)]
            flat.append((0, node.feat, node.thresh, left_idx, right_idx))
    return flat


def evaluate_tree(flat, X):
    preds = np.zeros(len(X), dtype=np.int64)
    for i, x in enumerate(X):
        node_idx = 0
        while True:
            is_leaf, a, b, left, right = flat[node_idx]
            if is_leaf:
                preds[i] = a
                break
            feat, thresh = a, b
            if x[feat] <= thresh:
                node_idx = left
            else:
                node_idx = right
    return preds


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X_all)
    split = int(n * (1 - TUNE_FRAC))
    X_tr, y_tr = X_all[:split], y_all[:split]
    X_val, y_val = X_all[split:], y_all[split:]

    best_acc = -1.0
    best_params = None
    best_flat = None

    for max_depth in PARAM_GRID['max_depth']:
        for min_samples_leaf in PARAM_GRID['min_samples_leaf']:
            root = build_tree(X_tr, y_tr, 0, max_depth, min_samples_leaf)
            flat = flatten_tree(root)
            preds = evaluate_tree(flat, X_val)
            acc = accuracy(y_val, preds)
            if acc > best_acc + 1e-12:
                best_acc = acc
                best_params = (max_depth, min_samples_leaf)
                best_flat = flat

    # retrain on all data
    root = build_tree(X_all, y_all, 0, best_params[0], best_params[1])
    flat = flatten_tree(root)

    # export
    magic = 0x54524545  # "TREE" little-endian
    n_nodes = len(flat)
    n_classes = card["classes"]
    header = struct.pack("<3I", magic, n_nodes, n_classes)
    body = bytearray()
    for is_leaf, a, b, left, right in flat:
        body.append(is_leaf)
        body.append(a & 0xFF)      # class (0-9) or feature (0-63)
        body.append(b & 0xFF)      # threshold (0-16) or 0
        body.extend(struct.pack("<ii", left, right))
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Reads flat CART tree, traverses for each 64-byte record, outputs class byte. */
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
    uint8_t feat_or_class;
    uint8_t thresh;
    int32_t left;
    int32_t right;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x54524545) { fprintf(stderr, "bad weights: magic\n"); return 3; }
    uint32_t n_nodes = hd[1];
    uint32_t n_classes = hd[2];
    if (n_classes != 10) { fprintf(stderr, "bad weights: classes %u\n", n_classes); return 3; }
    size_t expected = 12 + n_nodes * sizeof(Node);
    if (nw != (long)expected) { fprintf(stderr, "bad weights: size %ld != %zu\n", nw, expected); return 3; }
    Node *nodes = (Node *)(wb + 12);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        int node_idx = 0;
        while (1) {
            Node *nd = &nodes[node_idx];
            if (nd->is_leaf) {
                unsigned char cls = nd->feat_or_class;
                put_rec(stdout, &cls, 1);
                break;
            }
            if (xi[nd->feat_or_class] <= nd->thresh)
                node_idx = nd->left;
            else
                node_idx = nd->right;
        }
    }
    return 0;
}
```