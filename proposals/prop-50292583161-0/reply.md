```hypothesis
Random forest (label-rf) captures non-linear temporal patterns (spikes, level shifts, frequency changes) via axis-aligned splits on raw bytes. With 20 trees of depth ≤10, inference costs ~200 node evaluations per window (extremely low). If it fails to beat label-linear, dev accuracy will be ≤ label-linear due to overfitting on 4000 samples or insufficient tree depth for global frequency changes.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 42
N_ESTIMATORS_GRID = [10, 20, 30]
MAX_DEPTH_GRID = [5, 10, 15]
MIN_SAMPLES_SPLIT = 2
MIN_SAMPLES_LEAF = 1
MAX_FEATURES = 8  # sqrt(64)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class Node:
    __slots__ = ("is_leaf", "feature", "threshold", "left", "right", "class_label")
    def __init__(self, is_leaf, feature=0, threshold=0, left=-1, right=-1, class_label=0):
        self.is_leaf = is_leaf
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.class_label = class_label

def gini(y):
    if len(y) == 0: return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, rng, max_features):
    n, d = X.shape
    if n < MIN_SAMPLES_SPLIT: return None, None, None
    feat_idx = rng.choice(d, size=min(max_features, d), replace=False)
    best_gini = 1.0
    best_feat = best_thr = None
    for f in feat_idx:
        vals = X[:, f]
        uniq = np.unique(vals)
        if len(uniq) == 1: continue
        thresholds = (uniq[:-1] + uniq[1:]) / 2.0
        for thr in thresholds:
            left = y[vals <= thr]
            right = y[vals > thr]
            if len(left) < MIN_SAMPLES_LEAF or len(right) < MIN_SAMPLES_LEAF: continue
            g = (len(left) * gini(left) + len(right) * gini(right)) / n
            if g < best_gini:
                best_gini = g
                best_feat = f
                best_thr = thr
    return best_feat, best_thr, best_gini

def build_tree(X, y, depth, rng, max_features):
    if depth == 0 or len(np.unique(y)) == 1 or len(y) < MIN_SAMPLES_SPLIT:
        return Node(True, class_label=int(np.bincount(y).argmax()))
    feat, thr, _ = best_split(X, y, rng, max_features)
    if feat is None:
        return Node(True, class_label=int(np.bincount(y).argmax()))
    left_mask = X[:, feat] <= thr
    right_mask = ~left_mask
    left = build_tree(X[left_mask], y[left_mask], depth - 1, rng, max_features)
    right = build_tree(X[right_mask], y[right_mask], depth - 1, rng, max_features)
    node = Node(False, feature=feat, threshold=int(np.floor(thr)))
    node.left = left
    node.right = right
    return node

def flatten_tree(root):
    nodes = []
    def dfs(n):
        idx = len(nodes)
        nodes.append(n)
        if not n.is_leaf:
            n.left = dfs(n.left)
            n.right = dfs(n.right)
        return idx
    dfs(root)
    # replace child Node objects with indices
    for n in nodes:
        if not n.is_leaf:
            n.left = nodes.index(n.left)
            n.right = nodes.index(n.right)
    return nodes

def predict_tree(nodes, x):
    idx = 0
    while True:
        n = nodes[idx]
        if n.is_leaf:
            return n.class_label
        if x[n.feature] <= n.threshold:
            idx = n.left
        else:
            idx = n.right

def train_forest(X, y, n_estimators, max_depth, rng):
    n = X.shape[0]
    trees = []
    for _ in range(n_estimators):
        idx = rng.choice(n, n, replace=True)
        tree = build_tree(X[idx], y[idx], max_depth, rng, MAX_FEATURES)
        trees.append(flatten_tree(tree))
    return trees

def evaluate_forest(trees, X, y):
    preds = np.zeros(len(y), dtype=int)
    for i, x in enumerate(X):
        votes = [predict_tree(t, x) for t in trees]
        preds[i] = np.bincount(votes).argmax()
    return np.mean(preds == y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    for n_est in N_ESTIMATORS_GRID:
        for max_d in MAX_DEPTH_GRID:
            trees = train_forest(X_tr, y_tr, n_est, max_d, rng)
            acc = evaluate_forest(trees, X_val, y_val)
            if acc > best_acc:
                best_acc = acc
                best_params = (n_est, max_d)
    print(f"Best params: n_est={best_params[0]}, max_depth={best_params[1]}, val_acc={best_acc:.4f}", file=sys.stderr)

    # retrain on all data
    rng = np.random.default_rng(SEED)
    final_trees = train_forest(X, y, best_params[0], best_params[1], rng)

    # serialize
    magic = 0x52463100  # "RF1\0"
    n_trees = len(final_trees)
    n_classes = 2
    n_features = X.shape[1]
    # header: magic, n_trees, n_classes, n_features
    out = struct.pack("<4i", magic, n_trees, n_classes, n_features)
    for tree in final_trees:
        n_nodes = len(tree)
        out += struct.pack("<i", n_nodes)
        for node in tree:
            if node.is_leaf:
                out += struct.pack("<BBBBiii", 1, 0, 0, 0, -1, -1, node.class_label)
            else:
                out += struct.pack("<BBBBiii", 0, node.feature, node.threshold, 0, node.left, node.right, 0)
    open(sys.argv[4], "wb").write(out)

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

typedef struct {
    uint8_t is_leaf;
    uint8_t feature;
    uint8_t threshold;
    uint8_t pad;
    int32_t left;
    int32_t right;
    int32_t class_label;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x52463100) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_trees = hd[1], n_classes = hd[2], n_features = hd[3];
    if (n_classes != 2 || n_features != 64 || n_trees <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    const unsigned char *ptr = wb + 16;
    const unsigned char *end = wb + nw;
    Node **trees = malloc(n_trees * sizeof(Node *));
    int *tree_nodes = malloc(n_trees * sizeof(int));
    for (int t = 0; t < n_trees; t++) {
        if (ptr + 4 > end) { fprintf(stderr, "truncated weights\n"); return 3; }
        int n_nodes = *(int32_t *)ptr; ptr += 4;
        if (n_nodes <= 0) { fprintf(stderr, "bad node count\n"); return 3; }
        if (ptr + (long)n_nodes * 16 > end) { fprintf(stderr, "truncated weights\n"); return 3; }
        trees[t] = (Node *)ptr;
        tree_nodes[t] = n_nodes;
        ptr += (long)n_nodes * 16;
    }
    if (ptr != end) { fprintf(stderr, "extra bytes in weights\n"); return 3; }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != n_features) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, n_features); return 3; }
        int votes[2] = {0, 0};
        for (int t = 0; t < n_trees; t++) {
            int idx = 0;
            while (1) {
                Node *n = &trees[t][idx];
                if (n->is_leaf) {
                    votes[n->class_label]++;
                    break;
                }
                if (xi[n->feature] <= n->threshold) idx = n->left;
                else idx = n->right;
            }
        }
        unsigned char best = (votes[1] > votes[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```