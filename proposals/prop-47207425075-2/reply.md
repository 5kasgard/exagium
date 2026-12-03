```hypothesis
Family: label-tree (single CART decision tree on raw byte features).
Why: Adult has 14 byte columns (mix of ordinal/categorical). A depth-limited tree captures non-linear interactions that logistic regression misses, while staying extremely fast at inference (few dozen branches per item). The raw bytes avoid the one-hot expansion of label-linear, keeping the model tiny and cache-friendly.
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or Ir/item ≥ 1000 (more than label-mlp16).
```

```python
"""label-tree: single CART decision tree on 14-byte records.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format (little-endian):
  uint32 magic=0x54524545 ('TREE'), int32 d=14, int32 C=2, int32 n_nodes
  per node (int32 each): feature, split_type, value, left, right, leaf_class
  split_type: 0 = categorical equality (byte == value), 1 = ordinal threshold (byte <= value)
  leaf_class: 0 or 1 (valid only when left==right==-1)
Hyperparameters (max_depth, min_leaf) chosen on last 20% of train.in (tuning split).
"""
import json, math, struct, sys

import numpy as np

SEED = 1
TUNE_FRAC = 0.2
MAX_DEPTH_CANDIDATES = [4, 5, 6, 7, 8, 9, 10]
MIN_LEAF_CANDIDATES = [5, 10, 20, 50]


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


def best_split(X, y, types, min_leaf):
    n, d = X.shape
    best_gain = -1.0
    best_feat = best_type = best_val = -1
    parent_gini = gini(y)
    for j in range(d):
        col = X[:, j]
        if types[j] == "ordinal":
            # thresholds 0..254
            for thr in range(255):
                left = col <= thr
                right = ~left
                if left.sum() < min_leaf or right.sum() < min_leaf:
                    continue
                gain = parent_gini - (left.sum() * gini(y[left]) + right.sum() * gini(y[right])) / n
                if gain > best_gain:
                    best_gain, best_feat, best_type, best_val = gain, j, 1, thr
        else:
            # categorical: split on each present value
            vals = np.unique(col)
            for v in vals:
                left = col == v
                right = ~left
                if left.sum() < min_leaf or right.sum() < min_leaf:
                    continue
                gain = parent_gini - (left.sum() * gini(y[left]) + right.sum() * gini(y[right])) / n
                if gain > best_gain:
                    best_gain, best_feat, best_type, best_val = gain, j, 0, int(v)
    return best_feat, best_type, best_val, best_gain


class Node:
    __slots__ = ("feat", "type", "val", "left", "right", "leaf_class", "depth")
    def __init__(self, depth):
        self.depth = depth
        self.feat = self.type = self.val = -1
        self.left = self.right = None
        self.leaf_class = -1


def build_tree(X, y, types, max_depth, min_leaf, depth=0):
    node = Node(depth)
    # stopping criteria
    if depth >= max_depth or len(y) < 2 * min_leaf or gini(y) == 0.0:
        node.leaf_class = int(np.bincount(y).argmax())
        return node
    feat, typ, val, gain = best_split(X, y, types, min_leaf)
    if gain <= 0:
        node.leaf_class = int(np.bincount(y).argmax())
        return node
    node.feat, node.type, node.val = feat, typ, val
    if typ == 1:  # ordinal threshold
        left_mask = X[:, feat] <= val
    else:
        left_mask = X[:, feat] == val
    node.left = build_tree(X[left_mask], y[left_mask], types, max_depth, min_leaf, depth + 1)
    node.right = build_tree(X[~left_mask], y[~left_mask], types, max_depth, min_leaf, depth + 1)
    return node


def flatten_tree(root):
    nodes = []
    def dfs(n):
        idx = len(nodes)
        nodes.append(n)
        if n.left is not None:
            dfs(n.left)
            dfs(n.right)
    dfs(root)
    # convert to arrays
    feat = np.array([n.feat for n in nodes], dtype=np.int32)
    typ = np.array([n.type for n in nodes], dtype=np.int32)
    val = np.array([n.val for n in nodes], dtype=np.int32)
    left = np.array([nodes.index(n.left) if n.left else -1 for n in nodes], dtype=np.int32)
    right = np.array([nodes.index(n.right) if n.right else -1 for n in nodes], dtype=np.int32)
    leaf = np.array([n.leaf_class for n in nodes], dtype=np.int32)
    return feat, typ, val, left, right, leaf


def predict_tree(X, feat, typ, val, left, right, leaf):
    n = X.shape[0]
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        node = 0
        while left[node] != -1:
            f, t, v = feat[node], typ[node], val[node]
            if t == 1:
                go_left = X[i, f] <= v
            else:
                go_left = X[i, f] == v
            node = left[node] if go_left else right[node]
        out[i] = leaf[node]
    return out


def main():
    card = json.load(open(sys.argv[1]))
    types = card["input"]["types"]
    d = card["input"]["bytes"]
    C = card["classes"]

    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    n = len(X_all)
    tune_size = int(n * TUNE_FRAC)
    train_size = n - tune_size
    X_train, y_train = X_all[:train_size], y_all[:train_size]
    X_tune, y_tune = X_all[train_size:], y_all[train_size:]

    best_acc = -1.0
    best_params = None
    best_tree = None
    rng = np.random.default_rng(SEED)

    for max_depth in MAX_DEPTH_CANDIDATES:
        for min_leaf in MIN_LEAF_CANDIDATES:
            root = build_tree(X_train, y_train, types, max_depth, min_leaf)
            feat, typ, val, left, right, leaf = flatten_tree(root)
            pred = predict_tree(X_tune, feat, typ, val, left, right, leaf)
            acc = (pred == y_tune).mean()
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_leaf)
                best_tree = (feat, typ, val, left, right, leaf)

    # retrain on all data with best params
    max_depth, min_leaf = best_params
    root = build_tree(X_all, y_all, types, max_depth, min_leaf)
    feat, typ, val, left, right, leaf = flatten_tree(root)

    # write weights
    n_nodes = len(feat)
    magic = 0x54524545  # 'TREE'
    hdr = struct.pack("<4i", magic, d, C, n_nodes)
    body = b"".join(struct.pack("<6i", feat[i], typ[i], val[i], left[i], right[i], leaf[i]) for i in range(n_nodes))
    open(sys.argv[4], "wb").write(hdr + body)


if __name__ == "__main__":
    main()
```

```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes. Output record: 1 byte (class 0/1).
 * Weights format matches train.py (little-endian). */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x54524545) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], n_nodes = hd[3];
    if (d != 14 || C != 2 || n_nodes <= 0) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected = 16 + (long)n_nodes * 24; /* 6 int32 per node */
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    int32_t *nodes = hd + 4; /* flat array: feat, type, val, left, right, leaf per node */
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int node = 0;
        while (1) {
            int32_t feat = nodes[node * 6 + 0];
            int32_t type = nodes[node * 6 + 1];
            int32_t val  = nodes[node * 6 + 2];
            int32_t left = nodes[node * 6 + 3];
            int32_t right= nodes[node * 6 + 4];
            int32_t leaf = nodes[node * 6 + 5];
            if (left == -1 && right == -1) {
                unsigned char out = (unsigned char)leaf;
                put_rec(stdout, &out, 1);
                break;
            }
            unsigned char xv = xi[feat];
            int go_left = (type == 1) ? (xv <= val) : (xv == val);
            node = go_left ? left : right;
        }
    }
    return 0;
}
```