```hypothesis
We propose a random forest family "label-rf". Random forests capture non-linear pixel interactions in optdigits, often surpassing linear models. With ~20 trees of depth ≤15, we target >0.97 dev accuracy (vs label-linear 0.961) at comparable or lower CPU cost (tree traversals are fast). If dev accuracy ≤0.965 or cost per item exceeds label-linear, the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

# Fixed seeds for determinism
MASTER_SEED = 1
FINAL_SEED = 999

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class Node:
    __slots__ = ('is_leaf', 'feature', 'threshold', 'left', 'right', 'probs')
    def __init__(self, is_leaf, feature=0, threshold=0, left=-1, right=-1, probs=None):
        self.is_leaf = is_leaf
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.probs = probs if probs is not None else np.zeros(10, dtype=np.float32)

def build_tree(X, y, max_depth, min_samples_leaf, n_features_subset, rng, depth=0):
    n_samples = X.shape[0]
    classes = np.bincount(y, minlength=10)
    if depth == max_depth or n_samples <= min_samples_leaf or np.count_nonzero(classes) == 1:
        probs = (classes / n_samples).astype(np.float32)
        return Node(True, probs=probs)
    features = rng.choice(64, n_features_subset, replace=False)
    best_gini = 1.0
    best_feature = -1
    best_threshold = -1
    best_left_mask = None
    best_right_mask = None
    for f in features:
        vals = X[:, f]
        unique_vals = np.unique(vals)
        for thresh in unique_vals[:-1]:
            left_mask = vals <= thresh
            right_mask = ~left_mask
            if left_mask.sum() == 0 or right_mask.sum() == 0:
                continue
            left_classes = np.bincount(y[left_mask], minlength=10)
            right_classes = np.bincount(y[right_mask], minlength=10)
            left_gini = 1.0 - np.sum((left_classes / left_mask.sum())**2)
            right_gini = 1.0 - np.sum((right_classes / right_mask.sum())**2)
            weighted_gini = (left_mask.sum() * left_gini + right_mask.sum() * right_gini) / n_samples
            if weighted_gini < best_gini:
                best_gini = weighted_gini
                best_feature = f
                best_threshold = thresh
                best_left_mask = left_mask
                best_right_mask = right_mask
    if best_feature == -1:
        probs = (classes / n_samples).astype(np.float32)
        return Node(True, probs=probs)
    left_tree = build_tree(X[best_left_mask], y[best_left_mask], max_depth, min_samples_leaf, n_features_subset, rng, depth+1)
    right_tree = build_tree(X[best_right_mask], y[best_right_mask], max_depth, min_samples_leaf, n_features_subset, rng, depth+1)
    return Node(False, feature=best_feature, threshold=best_threshold, left=left_tree, right=right_tree)

def tree_to_flat(root):
    nodes = []
    def flatten(node):
        idx = len(nodes)
        if node.is_leaf:
            nodes.append(Node(True, probs=node.probs))
        else:
            nodes.append(Node(False, feature=node.feature, threshold=node.threshold, left=-1, right=-1))
            left_idx = flatten(node.left)
            right_idx = flatten(node.right)
            nodes[idx].left = left_idx
            nodes[idx].right = right_idx
        return idx
    flatten(root)
    return nodes

def predict_tree(nodes, x):
    idx = 0
    while True:
        node = nodes[idx]
        if node.is_leaf:
            return node.probs
        if x[node.feature] <= node.threshold:
            idx = node.left
        else:
            idx = node.right

def train_forest(X, y, n_trees, max_depth, min_samples_leaf, n_features_subset, seed):
    rng = np.random.default_rng(seed)
    forest = []
    n_samples = X.shape[0]
    for t in range(n_trees):
        # bootstrap sample
        idx = rng.integers(0, n_samples, n_samples)
        X_boot = X[idx]
        y_boot = y[idx]
        tree = build_tree(X_boot, y_boot, max_depth, min_samples_leaf, n_features_subset, rng)
        forest.append(tree_to_flat(tree))
    return forest

def predict_forest(forest, X):
    n = X.shape[0]
    probs_sum = np.zeros((n, 10), dtype=np.float32)
    for tree in forest:
        for i in range(n):
            probs_sum[i] += predict_tree(tree, X[i])
    return probs_sum / len(forest)

def evaluate_forest(forest, X, y):
    preds = predict_forest(forest, X).argmax(axis=1)
    return (preds == y).mean()

def serialize_forest(forest, n_classes, n_features, outfile):
    MAGIC = 0x464F5245  # "FORE"
    n_trees = len(forest)
    # Compute total size for validation
    total_nodes = sum(len(tree) for tree in forest)
    node_size = 4 + 4 + 1 + 1 + 1 + 1 + 4*10  # left,right,feature,threshold,is_leaf,pad,probs[10]
    expected_size = 4 + 4 + 4 + 4 + sum(4 + len(tree)*node_size for tree in forest)
    # Write
    with open(outfile, "wb") as f:
        f.write(struct.pack("<I", MAGIC))
        f.write(struct.pack("<I", n_trees))
        f.write(struct.pack("<I", n_classes))
        f.write(struct.pack("<I", n_features))
        for tree in forest:
            f.write(struct.pack("<I", len(tree)))
            for node in tree:
                f.write(struct.pack("<iiBBBB", node.left, node.right, node.feature, node.threshold, 1 if node.is_leaf else 0, 0))
                f.write(node.probs.astype("<f4").tobytes())

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    n_val = int(0.2 * n)
    # validation split: last 20%
    X_train, X_val = X[:-n_val], X[-n_val:]
    y_train, y_val = y[:-n_val], y[-n_val:]

    # Grid search
    param_grid = {
        'n_trees': [10, 20, 30],
        'max_depth': [10, 15, 20],
        'min_samples_leaf': [1, 5],
    }
    n_features_subset = 8  # sqrt(64)
    best_acc = -1.0
    best_params = None
    best_forest = None

    for i, n_trees in enumerate(param_grid['n_trees']):
        for j, max_depth in enumerate(param_grid['max_depth']):
            for k, min_samples_leaf in enumerate(param_grid['min_samples_leaf']):
                seed = MASTER_SEED + i*1000 + j*100 + k*10
                forest = train_forest(X_train, y_train, n_trees, max_depth, min_samples_leaf, n_features_subset, seed)
                acc = evaluate_forest(forest, X_val, y_val)
                print(f"  n_trees={n_trees}, max_depth={max_depth}, min_samples_leaf={min_samples_leaf} -> val_acc={acc:.4f}", file=sys.stderr)
                if acc > best_acc or (acc == best_acc and n_trees < best_params[0]):
                    best_acc = acc
                    best_params = (n_trees, max_depth, min_samples_leaf)
                    best_forest = forest

    print(f"Best params: n_trees={best_params[0]}, max_depth={best_params[1]}, min_samples_leaf={best_params[2]}, val_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best params
    final_forest = train_forest(X, y, *best_params, n_features_subset, FINAL_SEED)
    serialize_forest(final_forest, card["classes"], card["input"]["bytes"], sys.argv[4])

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
    int32_t left, right;
    uint8_t feature;
    uint8_t threshold;
    uint8_t is_leaf;
    uint8_t pad;
    float probs[10];
} Node;

typedef struct {
    int32_t n_nodes;
    Node *nodes;
} Tree;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wbuf;
    if (nw < 16 || hd[0] != 0x464F5245) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_trees = hd[1], n_classes = hd[2], n_features = hd[3];
    if (n_classes != 10 || n_features != 64 || n_trees <= 0) { fprintf(stderr, "bad weights header\n"); return 3; }

    // Validate total size
    long expected = 16;
    Tree *trees = malloc(n_trees * sizeof(Tree));
    unsigned char *p = wbuf + 16;
    for (int t = 0; t < n_trees; t++) {
        if (p + 4 > wbuf + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        int32_t n_nodes = *(int32_t *)p; p += 4;
        long node_bytes = (long)n_nodes * sizeof(Node);
        if (p + node_bytes > wbuf + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        trees[t].n_nodes = n_nodes;
        trees[t].nodes = (Node *)p;
        p += node_bytes;
        expected += 4 + node_bytes;
    }
    if (expected != nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(n_classes * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != n_features) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, n_features); return 3; }
        memset(acc, 0, n_classes * sizeof(float));
        for (int t = 0; t < n_trees; t++) {
            int idx = 0;
            while (1) {
                Node *node = &trees[t].nodes[idx];
                if (node->is_leaf) {
                    for (int c = 0; c < n_classes; c++) acc[c] += node->probs[c];
                    break;
                }
                if (xi[node->feature] <= node->threshold) idx = node->left;
                else idx = node->right;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < n_classes; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```