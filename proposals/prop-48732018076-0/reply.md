```hypothesis
Family: label-rforest (random forest of CART trees). Optdigits features are 64 ordinal pixels (0..16); trees split on single pixels with integer thresholds, so inference is fast integer comparisons. A forest of 20 trees depth 15 should reach ~97.5% dev accuracy (beating label-linear 96.1%) at lower Ir/item than label-gbdt. If dev accuracy stays ≤96.5% or Ir/item exceeds 20k, the hypothesis fails.
```
```python
"""Random forest for optdigits: train.py writes weights.bin with CART trees.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
N_TREES = 20
MAX_DEPTH = 15
MIN_SAMPLES_SPLIT = 2
MAX_FEATURES = 8  # sqrt(64)

rng = np.random.default_rng(SEED)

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
    probs = counts / len(y)
    return 1.0 - np.sum(probs * probs)

def weighted_gini(y1, y2):
    n1, n2 = len(y1), len(y2)
    if n1 + n2 == 0:
        return 0.0
    return (n1 * gini(y1) + n2 * gini(y2)) / (n1 + n2)

class Node:
    __slots__ = ("is_leaf", "feature", "threshold2", "left", "right", "class_label")
    def __init__(self, is_leaf, feature=0, threshold2=0, left=None, right=None, class_label=0):
        self.is_leaf = is_leaf
        self.feature = feature
        self.threshold2 = threshold2
        self.left = left
        self.right = right
        self.class_label = class_label

def build_tree(X, y, depth=0):
    n = X.shape[0]
    if depth >= MAX_DEPTH or n < MIN_SAMPLES_SPLIT or np.all(y == y[0]):
        # leaf: majority class
        vals, counts = np.unique(y, return_counts=True)
        return Node(True, class_label=int(vals[np.argmax(counts)]))
    # random feature subset
    feat_indices = rng.choice(X.shape[1], MAX_FEATURES, replace=False)
    best_gini = 1.0
    best_feat = -1
    best_thr2 = 0
    for f in feat_indices:
        vals = np.unique(X[:, f])
        if len(vals) <= 1:
            continue
        # thresholds are midpoints; store as integer*2
        for v1, v2 in zip(vals[:-1], vals[1:]):
            thr2 = v1 + v2  # == 2 * midpoint
            mask = X[:, f] * 2 <= thr2
            if not np.any(mask) or not np.any(~mask):
                continue
            gi = weighted_gini(y[mask], y[~mask])
            if gi < best_gini:
                best_gini = gi
                best_feat = f
                best_thr2 = thr2
    if best_feat == -1:
        vals, counts = np.unique(y, return_counts=True)
        return Node(True, class_label=int(vals[np.argmax(counts)]))
    mask = X[:, best_feat] * 2 <= best_thr2
    left = build_tree(X[mask], y[mask], depth + 1)
    right = build_tree(X[~mask], y[~mask], depth + 1)
    return Node(False, feature=int(best_feat), threshold2=int(best_thr2), left=left, right=right)

def flatten_tree(root):
    """Return list of nodes in post-order (children before parent), each node as tuple for packing."""
    nodes = []
    def dfs(node):
        if node.is_leaf:
            idx = len(nodes)
            nodes.append((1, node.class_label, 0, -1, -1))
            return idx
        left_idx = dfs(node.left)
        right_idx = dfs(node.right)
        idx = len(nodes)
        nodes.append((0, node.feature, node.threshold2, left_idx, right_idx))
        return idx
    dfs(root)
    return nodes

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # tuning split: last 20%
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    # hyperparameter search (small grid)
    best_acc = -1.0
    best_params = (N_TREES, MAX_DEPTH, MIN_SAMPLES_SPLIT)
    for nt in (10, 20, 30):
        for md in (10, 15, 20):
            for mss in (2, 5):
                # train forest on X_tr
                trees = []
                for t in range(nt):
                    # bootstrap sample
                    idx = rng.choice(split, split, replace=True)
                    tree = build_tree(X_tr[idx], y_tr[idx])
                    trees.append(tree)
                # evaluate on X_val
                votes = np.zeros((len(X_val), C), dtype=np.int32)
                for tree in trees:
                    nodes = flatten_tree(tree)
                    # convert to arrays for fast inference
                    is_leaf = np.array([n[0] for n in nodes], dtype=np.uint8)
                    feat = np.array([n[1] for n in nodes], dtype=np.uint8)
                    thr2 = np.array([n[2] for n in nodes], dtype=np.uint8)
                    left = np.array([n[3] for n in nodes], dtype=np.int32)
                    right = np.array([n[4] for n in nodes], dtype=np.int32)
                    for i, x in enumerate(X_val):
                        node_idx = len(nodes) - 1  # root is last in post-order
                        while not is_leaf[node_idx]:
                            f = feat[node_idx]
                            if x[f] * 2 <= thr2[node_idx]:
                                node_idx = left[node_idx]
                            else:
                                node_idx = right[node_idx]
                        votes[i, feat[node_idx]] += 1  # feat[node_idx] is class_label for leaf
                pred = np.argmax(votes, axis=1)
                acc = np.mean(pred == y_val)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (nt, md, mss)
    # retrain on full data with best params
    nt, md, mss = best_params
    global MAX_DEPTH, MIN_SAMPLES_SPLIT, N_TREES
    MAX_DEPTH, MIN_SAMPLES_SPLIT, N_TREES = md, mss, nt
    trees = []
    for t in range(nt):
        idx = rng.choice(n, n, replace=True)
        tree = build_tree(X[idx], y[idx])
        trees.append(tree)
    # serialize
    # header: magic, n_trees, n_features, n_classes
    MAGIC = 0x52460001  # 'RF' + version
    out = struct.pack("<4I", MAGIC, nt, d, C)
    for tree in trees:
        nodes = flatten_tree(tree)
        out += struct.pack("<I", len(nodes))
        for nd in nodes:
            # is_leaf (uint8), feature/class (uint8), threshold2 (uint8), padding (uint8), left (int32), right (int32)
            out += struct.pack("<4B2i", nd[0], nd[1], nd[2], 0, nd[3], nd[4])
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Random forest inference for optdigits: ./infer weights.bin in.rec N
 * Each input record is 64 bytes (pixel values 0..16). Output is one byte class 0..9. */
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
    uint8_t feature_or_class;
    uint8_t threshold2;
    uint8_t padding;
    int32_t left;
    int32_t right;
} Node;
#pragma pack(pop)

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x52460001) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t n_trees = hd[1], d = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad header\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    const unsigned char *wp = wb + 16;
    long w_remaining = nw - 16;
    // read all trees into memory
    Node **trees = malloc(n_trees * sizeof(Node *));
    uint32_t *tree_sizes = malloc(n_trees * sizeof(uint32_t));
    for (uint32_t t = 0; t < n_trees; t++) {
        if (w_remaining < 4) { fprintf(stderr, "truncated weights\n"); return 3; }
        uint32_t n_nodes = *(uint32_t *)wp;
        wp += 4; w_remaining -= 4;
        if (w_remaining < (long)n_nodes * 12) { fprintf(stderr, "truncated weights\n"); return 3; }
        trees[t] = (Node *)wp;
        tree_sizes[t] = n_nodes;
        wp += n_nodes * 12;
        w_remaining -= n_nodes * 12;
    }
    // vote buffer
    int *votes = calloc(C, sizeof(int));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        memset(votes, 0, C * sizeof(int));
        for (uint32_t t = 0; t < n_trees; t++) {
            const Node *nodes = trees[t];
            uint32_t n_nodes = tree_sizes[t];
            uint32_t node_idx = n_nodes - 1; // root is last in post-order
            while (1) {
                const Node *nd = &nodes[node_idx];
                if (nd->is_leaf) {
                    votes[nd->feature_or_class]++;
                    break;
                }
                uint8_t f = nd->feature_or_class;
                if (xi[f] * 2 <= nd->threshold2)
                    node_idx = nd->left;
                else
                    node_idx = nd->right;
            }
        }
        unsigned char best = 0;
        for (uint32_t c = 1; c < C; c++)
            if (votes[c] > votes[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```