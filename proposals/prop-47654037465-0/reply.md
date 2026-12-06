```hypothesis
A single CART decision tree with max-depth tuned on the held-out 20% should capture non-linear pixel interactions in the 8x8 grid, beating the linear model's 0.9613 while keeping inference to a few dozen integer comparisons per item. If dev accuracy stays ≤0.9613, the task is essentially linear or the tree overfits despite depth tuning.
```
```python
"""label-tree: single CART decision tree for ordinal byte features.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, struct, sys
import numpy as np

SEED = 1
MIN_SAMPLES_SPLIT = 10
MIN_SAMPLES_LEAF = 5
MAX_DEPTH_CANDIDATES = [3, 4, 5, 6, 7, 8, 9, 10, 12, 15]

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

def best_split(X, y, rng):
    n, d = X.shape
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    for f in range(d):
        vals = np.unique(X[:, f])
        if len(vals) <= 1:
            continue
        # thresholds are midpoints between consecutive integer values
        thresholds = (vals[:-1] + vals[1:]) * 0.5
        for t in thresholds:
            left_mask = X[:, f] <= t
            right_mask = ~left_mask
            if left_mask.sum() < MIN_SAMPLES_LEAF or right_mask.sum() < MIN_SAMPLES_LEAF:
                continue
            g = (left_mask.sum() * gini(y[left_mask]) + right_mask.sum() * gini(y[right_mask])) / n
            if g < best_gini:
                best_gini = g
                best_feat = f
                best_thresh = t
    return best_feat, best_thresh, best_gini

class Node:
    __slots__ = ('is_leaf', 'class_label', 'feature', 'threshold', 'left', 'right')
    def __init__(self):
        self.is_leaf = False
        self.class_label = 0
        self.feature = 0
        self.threshold = 0.0
        self.left = None
        self.right = None

def build_tree(X, y, depth, max_depth):
    node = Node()
    if depth >= max_depth or len(y) < MIN_SAMPLES_SPLIT or gini(y) == 0.0:
        node.is_leaf = True
        node.class_label = int(np.bincount(y).argmax())
        return node
    feat, thresh, _ = best_split(X, y, None)
    if feat == -1:
        node.is_leaf = True
        node.class_label = int(np.bincount(y).argmax())
        return node
    left_mask = X[:, feat] <= thresh
    right_mask = ~left_mask
    node.is_leaf = False
    node.feature = feat
    node.threshold = thresh
    node.left = build_tree(X[left_mask], y[left_mask], depth + 1, max_depth)
    node.right = build_tree(X[right_mask], y[right_mask], depth + 1, max_depth)
    return node

def tree_to_arrays(root):
    nodes = []
    def dfs(n):
        idx = len(nodes)
        nodes.append(n)
        if not n.is_leaf:
            n.left = dfs(n.left)
            n.right = dfs(n.right)
        return idx
    dfs(root)
    # convert to flat arrays
    is_leaf = np.array([n.is_leaf for n in nodes], dtype=np.uint8)
    class_label = np.array([n.class_label if n.is_leaf else 0 for n in nodes], dtype=np.uint8)
    feature = np.array([n.feature if not n.is_leaf else 0 for n in nodes], dtype=np.uint8)
    threshold = np.array([int(n.threshold) if not n.is_leaf else 0 for n in nodes], dtype=np.uint8)  # integer part
    left = np.array([nodes.index(n.left) if not n.is_leaf else 0 for n in nodes], dtype=np.uint32)
    right = np.array([nodes.index(n.right) if not n.is_leaf else 0 for n in nodes], dtype=np.uint32)
    return is_leaf, class_label, feature, threshold, left, right

def write_weights(path, n_features, n_classes, is_leaf, class_label, feature, threshold, left, right):
    n_nodes = len(is_leaf)
    magic = 0x54524545  # 'TREE'
    version = 1
    header = struct.pack("<5I", magic, version, n_nodes, n_features, n_classes)
    body = bytearray()
    for i in range(n_nodes):
        body.append(is_leaf[i])
        if is_leaf[i]:
            body.append(class_label[i])
        else:
            body.append(feature[i])
            body.append(threshold[i])
            body.extend(struct.pack("<II", left[i], right[i]))
    open(path, "wb").write(header + body)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    # split: last 20% for tuning
    split = int(n * 0.8)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    best_depth = MAX_DEPTH_CANDIDATES[0]
    best_acc = -1.0
    for max_depth in MAX_DEPTH_CANDIDATES:
        root = build_tree(X_train, y_train, 0, max_depth)
        # predict on tuning
        def predict_one(x, node):
            while not node.is_leaf:
                if x[node.feature] <= node.threshold:
                    node = node.left
                else:
                    node = node.right
            return node.class_label
        preds = np.array([predict_one(x, root) for x in X_tune])
        acc = (preds == y_tune).mean()
        if acc > best_acc or (acc == best_acc and max_depth < best_depth):
            best_acc = acc
            best_depth = max_depth
    # retrain on all data
    root = build_tree(X, y, 0, best_depth)
    is_leaf, class_label, feature, threshold, left, right = tree_to_arrays(root)
    write_weights(sys.argv[4], d, C, is_leaf, class_label, feature, threshold, left, right)

if __name__ == "__main__":
    main()
```
```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Each input record is 64 bytes; output is one byte (class index). */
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
    uint8_t class_label;
    uint8_t feature;
    uint8_t threshold;
    uint32_t left;
    uint32_t right;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x54524545 || hd[1] != 1) { fprintf(stderr, "bad weights magic/version\n"); return 3; }
    uint32_t n_nodes = hd[2], n_features = hd[3], n_classes = hd[4];
    if (n_features != 64 || n_classes != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }
    unsigned char *ptr = wb + 20;
    Node *nodes = malloc(n_nodes * sizeof(Node));
    for (uint32_t i = 0; i < n_nodes; i++) {
        if (ptr + 1 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        nodes[i].is_leaf = *ptr++;
        if (nodes[i].is_leaf) {
            if (ptr + 1 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
            nodes[i].class_label = *ptr++;
            nodes[i].feature = nodes[i].threshold = 0;
            nodes[i].left = nodes[i].right = 0;
        } else {
            if (ptr + 1 + 1 + 4 + 4 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
            nodes[i].feature = *ptr++;
            nodes[i].threshold = *ptr++;
            nodes[i].left = *(uint32_t *)ptr; ptr += 4;
            nodes[i].right = *(uint32_t *)ptr; ptr += 4;
            nodes[i].class_label = 0;
        }
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        uint32_t node_idx = 0;
        while (!nodes[node_idx].is_leaf) {
            if (xi[nodes[node_idx].feature] <= nodes[node_idx].threshold)
                node_idx = nodes[node_idx].left;
            else
                node_idx = nodes[node_idx].right;
        }
        unsigned char out = nodes[node_idx].class_label;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```