```hypothesis
Family: label-tree (single CART decision tree on raw byte features).
Why: The adult dataset has 14 mixed ordinal/categorical features; a shallow tree captures non-linear interactions that linear models miss, while inference is just a few branch predictions (very low CPU cost). We tune max_depth and min_samples_leaf on the last 20% of train.in.
Failure: If dev accuracy ≤ label-linear (0.8524) or instructions/item ≥ label-linear (719), the hypothesis fails.
```

```python
"""label-tree: single CART decision tree for tabular byte features.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only."""
import json, struct, sys, math
import numpy as np

SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

class Node:
    __slots__ = ("feature", "threshold", "left", "right", "leaf_class", "is_leaf")
    def __init__(self, feature=-1, threshold=0, left=None, right=None, leaf_class=0):
        self.feature = feature      # -1 for leaf
        self.threshold = threshold  # split value
        self.left = left
        self.right = right
        self.leaf_class = leaf_class
        self.is_leaf = (feature == -1)

def gini(y):
    if len(y) == 0: return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, feature_types, min_samples_leaf):
    n, d = X.shape
    best_gini = 1.0
    best_feature = -1
    best_threshold = 0
    parent_gini = gini(y)
    for f in range(d):
        vals = X[:, f]
        if feature_types[f] == 0:  # ordinal
            # consider thresholds between sorted unique values
            uniq = np.unique(vals)
            if len(uniq) <= 1: continue
            # thresholds are midpoints (but since values are integers, we can use <= uniq[i])
            for v in uniq[:-1]:
                mask = vals <= v
                if mask.sum() < min_samples_leaf or (~mask).sum() < min_samples_leaf:
                    continue
                g = (mask.sum() * gini(y[mask]) + (~mask).sum() * gini(y[~mask])) / n
                if g < best_gini:
                    best_gini = g
                    best_feature = f
                    best_threshold = v
        else:  # categorical: equality split (value == v)
            uniq = np.unique(vals)
            for v in uniq:
                mask = vals == v
                if mask.sum() < min_samples_leaf or (~mask).sum() < min_samples_leaf:
                    continue
                g = (mask.sum() * gini(y[mask]) + (~mask).sum() * gini(y[~mask])) / n
                if g < best_gini:
                    best_gini = g
                    best_feature = f
                    best_threshold = v
    if best_feature == -1 or best_gini >= parent_gini:
        return None, None
    return best_feature, best_threshold

def build_tree(X, y, feature_types, max_depth, min_samples_leaf, depth=0):
    # stopping criteria
    if depth >= max_depth or len(y) < 2 * min_samples_leaf:
        leaf_class = np.bincount(y).argmax()
        return Node(leaf_class=leaf_class)
    # if pure
    if np.all(y == y[0]):
        return Node(leaf_class=y[0])
    split = best_split(X, y, feature_types, min_samples_leaf)
    if split[0] is None:
        leaf_class = np.bincount(y).argmax()
        return Node(leaf_class=leaf_class)
    f, th = split
    mask = (X[:, f] <= th) if feature_types[f] == 0 else (X[:, f] == th)
    left = build_tree(X[mask], y[mask], feature_types, max_depth, min_samples_leaf, depth+1)
    right = build_tree(X[~mask], y[~mask], feature_types, max_depth, min_samples_leaf, depth+1)
    return Node(feature=f, threshold=th, left=left, right=right)

def flatten_tree(root):
    """Returns list of nodes in BFS order, each as (feature, threshold, left_idx, right_idx, leaf_class)."""
    nodes = []
    queue = [root]
    idx_map = {root: 0}
    while queue:
        node = queue.pop(0)
        i = idx_map[node]
        if node.is_leaf:
            nodes.append((-1, 0, -1, -1, node.leaf_class))
        else:
            left_idx = len(nodes) + len(queue) + 1  # because we append left then right
            right_idx = left_idx + 1
            nodes.append((node.feature, node.threshold, left_idx, right_idx, 0))
            idx_map[node.left] = left_idx
            idx_map[node.right] = right_idx
            queue.append(node.left)
            queue.append(node.right)
    return nodes

def evaluate_tree(root, X, feature_types):
    preds = np.zeros(len(X), dtype=np.int64)
    for i, x in enumerate(X):
        node = root
        while not node.is_leaf:
            v = x[node.feature]
            if feature_types[node.feature] == 0:
                node = node.left if v <= node.threshold else node.right
            else:
                node = node.left if v == node.threshold else node.right
        preds[i] = node.leaf_class
    return preds

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    feature_types = np.array([0 if t == "ordinal" else 1 for t in card["input"]["types"]], dtype=np.uint8)
    n = len(X)
    # tuning split: last 20% in file order
    val_start = int(n * 0.8)
    X_train, y_train = X[:val_start], y[:val_start]
    X_val, y_val = X[val_start:], y[val_start:]

    # hyperparameter grid
    best_acc = -1.0
    best_params = None
    for max_depth in [3, 4, 5, 6, 7, 8]:
        for min_samples_leaf in [1, 5, 10, 20, 50]:
            tree = build_tree(X_train, y_train, feature_types, max_depth, min_samples_leaf)
            preds = evaluate_tree(tree, X_val, feature_types)
            acc = (preds == y_val).mean()
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_samples_leaf)
    print(f"Best params: depth={best_params[0]}, min_leaf={best_params[1]}, val_acc={best_acc:.4f}", file=sys.stderr)

    # retrain on full data
    final_tree = build_tree(X, y, feature_types, best_params[0], best_params[1])
    nodes = flatten_tree(final_tree)

    # serialize weights
    # magic: 0x45455254 ('TREE' little-endian)
    # d, C, feature_types[d], n_nodes, then nodes (5 int32 each)
    d = X.shape[1]
    C = card["classes"]
    n_nodes = len(nodes)
    header = struct.pack("<III", 0x45455254, d, C)
    header += feature_types.tobytes()
    header += struct.pack("<I", n_nodes)
    node_data = b""
    for (f, th, l, r, lc) in nodes:
        node_data += struct.pack("<iiiii", f, th, l, r, lc)
    out = header + node_data
    # validate size
    expected = 4 + 4 + 4 + d + 4 + n_nodes * 20
    assert len(out) == expected, f"size mismatch {len(out)} vs {expected}"
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from weights). Output: 1 byte class index. */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    uint32_t magic = w[0] | w[1]<<8 | w[2]<<16 | (uint32_t)w[3]<<24;
    if (magic != 0x45455254) { fprintf(stderr, "bad weights: magic\n"); return 3; }
    int d = (int32_t)(w[4] | w[5]<<8 | w[6]<<16 | (uint32_t)w[7]<<24);
    int C = (int32_t)(w[8] | w[9]<<8 | w[10]<<16 | (uint32_t)w[11]<<24);
    if (d <= 0 || d > 256 || C <= 0 || C > 256) { fprintf(stderr, "bad weights: d/C\n"); return 3; }
    if (nw < 12 + d + 4) { fprintf(stderr, "bad weights: header\n"); return 3; }
    unsigned char *feature_types = w + 12;
    uint32_t n_nodes = feature_types[d] | feature_types[d+1]<<8 | feature_types[d+2]<<16 | (uint32_t)feature_types[d+3]<<24;
    long expected = 12 + d + 4 + (long)n_nodes * 20;
    if (nw != expected) { fprintf(stderr, "bad weights: size mismatch %ld vs %ld\n", nw, expected); return 3; }
    int32_t *nodes = (int32_t *)(w + 12 + d + 4);  // each node: feature, threshold, left, right, leaf_class

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int node_idx = 0;
        while (1) {
            int32_t *node = nodes + node_idx * 5;
            int feature = node[0];
            if (feature == -1) {  // leaf
                unsigned char cls = (unsigned char)node[4];
                put_rec(stdout, &cls, 1);
                break;
            }
            int threshold = node[1];
            int left = node[2];
            int right = node[3];
            unsigned char val = xi[feature];
            if (feature_types[feature] == 0) {  // ordinal
                node_idx = (val <= threshold) ? left : right;
            } else {  // categorical
                node_idx = (val == threshold) ? left : right;
            }
        }
    }
    return 0;
}
```