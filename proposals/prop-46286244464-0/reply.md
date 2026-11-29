```hypothesis
Family: label-tree (small CART decision tree, max depth 4).
Why: The Adult data has 14 byte-wide features (ordinal quantile bins + categorical indices). A depth-4 tree (≤15 splits) can model pairwise interactions that logistic regression misses, while inference is only a handful of integer comparisons per record — far cheaper than an MLP. Tuning max_depth and min_samples_leaf on the last 20% of train.in should yield a sweet spot above 0.8524 accuracy with ≤ 500 Ir/item.
Failure signal: If dev accuracy ≤ 0.8524 or Ir/item > 1000, the family does not improve on label-linear.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
TUNE_FRAC = 0.2
MAX_DEPTH_OPTS = [3, 4, 5]
MIN_LEAF_OPTS = [5, 10, 20]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini_impurity(y):
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, min_leaf):
    n, d = X.shape
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    for f in range(d):
        # histogram of class counts per feature value (0..255)
        hist = np.zeros((256, 2), dtype=np.int32)
        np.add.at(hist, (X[:, f], y), 1)
        left_counts = np.cumsum(hist, axis=0)[:-1]          # thresholds 0..254
        right_counts = hist.sum(axis=0) - left_counts
        left_total = left_counts.sum(axis=1)
        right_total = right_counts.sum(axis=1)
        mask = (left_total >= min_leaf) & (right_total >= min_leaf)
        if not np.any(mask):
            continue
        left_p = left_counts[mask] / left_total[mask, None]
        right_p = right_counts[mask] / right_total[mask, None]
        left_gini = 1.0 - np.sum(left_p * left_p, axis=1)
        right_gini = 1.0 - np.sum(right_p * right_p, axis=1)
        weighted = (left_total[mask] * left_gini + right_total[mask] * right_gini) / n
        idx = np.argmin(weighted)
        if weighted[idx] < best_gini:
            best_gini = weighted[idx]
            best_feat = f
            best_thresh = int(np.where(mask)[0][idx])
    return best_feat, best_thresh, best_gini

class Node:
    __slots__ = ("feat", "thresh", "left", "right", "cls", "idx")
    def __init__(self, feat=-1, thresh=0, left=None, right=None, cls=0):
        self.feat = feat      # -1 for leaf
        self.thresh = thresh
        self.left = left
        self.right = right
        self.cls = cls        # valid for leaf
        self.idx = -1         # filled during flattening

def build_tree(X, y, depth, max_depth, min_leaf):
    if depth == max_depth or len(y) < 2 * min_leaf or gini_impurity(y) == 0.0:
        cls = int(np.bincount(y).argmax())
        return Node(cls=cls)
    feat, thresh, _ = best_split(X, y, min_leaf)
    if feat == -1:
        cls = int(np.bincount(y).argmax())
        return Node(cls=cls)
    left_mask = X[:, feat] <= thresh
    right_mask = ~left_mask
    left = build_tree(X[left_mask], y[left_mask], depth + 1, max_depth, min_leaf)
    right = build_tree(X[right_mask], y[right_mask], depth + 1, max_depth, min_leaf)
    return Node(feat=feat, thresh=thresh, left=left, right=right)

def flatten_tree(root):
    nodes = []
    def dfs(node):
        node.idx = len(nodes)
        nodes.append(node)
        if node.feat != -1:
            dfs(node.left)
            dfs(node.right)
    dfs(root)
    return nodes

def evaluate_tree(root, X, y):
    n = X.shape[0]
    pred = np.zeros(n, dtype=np.int64)
    for i in range(n):
        node = root
        while node.feat != -1:
            node = node.left if X[i, node.feat] <= node.thresh else node.right
        pred[i] = node.cls
    return np.mean(pred == y)

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y_all)
    split = int(n * (1 - TUNE_FRAC))
    X_train, X_tune = X_all[:split], X_all[split:]
    y_train, y_tune = y_all[:split], y_all[split:]

    best_acc = -1.0
    best_params = None
    best_tree = None
    rng = np.random.default_rng(SEED)

    for max_depth in MAX_DEPTH_OPTS:
        for min_leaf in MIN_LEAF_OPTS:
            tree = build_tree(X_train, y_train, 0, max_depth, min_leaf)
            acc = evaluate_tree(tree, X_tune, y_tune)
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_leaf)
                best_tree = tree

    # retrain on all data with best params
    final_tree = build_tree(X_all, y_all, 0, *best_params)
    nodes = flatten_tree(final_tree)

    # weights format: magic, num_nodes, num_features, num_classes, then per node: feat, thresh, left, right, cls
    magic = 0x54524545  # 'TREE'
    num_nodes = len(nodes)
    num_features = card["input"]["bytes"]
    num_classes = card["classes"]
    header = struct.pack("<4i", magic, num_nodes, num_features, num_classes)
    body = bytearray()
    for node in nodes:
        left_idx = node.left.idx if node.left else -1
        right_idx = node.right.idx if node.right else -1
        body += struct.pack("<5i", node.feat, node.thresh, left_idx, right_idx, node.cls)
    open(sys.argv[4], "wb").write(header + body)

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

typedef struct { int32_t feat, thresh, left, right, cls; } Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hdr = (int32_t *)wb;
    if (nw < 16 || hdr[0] != 0x54524545) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t num_nodes = hdr[1], num_features = hdr[2], num_classes = hdr[3];
    if (num_classes != 2 || num_features != 14) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + (long)num_nodes * 20;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node *)(wb + 16);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != num_features) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, num_features); return 3; }
        int idx = 0;
        while (1) {
            Node nd = nodes[idx];
            if (nd.feat == -1) { put_rec(stdout, (unsigned char *)&nd.cls, 1); break; }
            idx = (xi[nd.feat] <= (unsigned char)nd.thresh) ? nd.left : nd.right;
        }
    }
    return 0;
}
```