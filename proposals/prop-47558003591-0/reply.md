```hypothesis
Family: label-tiny-rf (deterministic random forest with shallow trees).
Why: Optdigits has non-linear boundaries (pixel interactions) that linear models miss. A small forest (20 trees, depth ≤5) captures this with only integer comparisons, so inference should be ~5k Ir/item (faster than label-mlp16's 8.7k) while exceeding label-linear's 0.9613 accuracy.
Failure: Dev accuracy ≤0.965 or Ir/item ≥10000.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
TUNE_FRAC = 0.2
GRID = {
    'n_trees': [10, 20, 30],
    'max_depth': [4, 5, 6],
    'min_leaf': [1, 2, 5],
}

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini(y):
    _, c = np.unique(y, return_counts=True)
    p = c / len(y)
    return 1.0 - np.sum(p * p)

class Node:
    __slots__ = ('feature', 'threshold', 'left', 'right', 'counts')
    def __init__(self, feature=-1, threshold=0, left=-1, right=-1, counts=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.counts = counts

def build_tree(X, y, depth, max_depth, min_leaf, n_classes, rng, n_features):
    if depth == max_depth or len(y) < min_leaf or np.all(y == y[0]):
        counts = np.bincount(y, minlength=n_classes).astype(np.int32)
        return Node(counts=counts)
    n_sub = max(1, int(math.sqrt(n_features)))
    feats = rng.choice(n_features, n_sub, replace=False)
    best_gini, best_f, best_t = 1.0, -1, -1
    for f in feats:
        vals = np.unique(X[:, f])
        for t in vals:
            mask = X[:, f] <= t
            if mask.sum() == 0 or (~mask).sum() == 0:
                continue
            g = (mask.sum() * gini(y[mask]) + (~mask).sum() * gini(y[~mask])) / len(y)
            if g < best_gini:
                best_gini, best_f, best_t = g, f, t
    if best_f == -1:
        counts = np.bincount(y, minlength=n_classes).astype(np.int32)
        return Node(counts=counts)
    mask = X[:, best_f] <= best_t
    left = build_tree(X[mask], y[mask], depth + 1, max_depth, min_leaf, n_classes, rng, n_features)
    right = build_tree(X[~mask], y[~mask], depth + 1, max_depth, min_leaf, n_classes, rng, n_features)
    return Node(feature=best_f, threshold=best_t, left=left, right=right)

def flatten_tree(root):
    nodes = []
    def dfs(node):
        idx = len(nodes)
        nodes.append(node)
        if node.feature != -1:
            node.left = dfs(node.left)
            node.right = dfs(node.right)
        return idx
    dfs(root)
    return nodes

def train_forest(X, y, n_trees, max_depth, min_leaf, n_classes, seed):
    n, n_features = X.shape
    forest = []
    for t in range(n_trees):
        rng = np.random.default_rng(seed + t)
        idx = rng.choice(n, n, replace=True)
        tree = build_tree(X[idx], y[idx], 0, max_depth, min_leaf, n_classes, rng, n_features)
        forest.append(flatten_tree(tree))
    return forest

def forest_to_bytes(forest, n_classes, n_features):
    # Header: magic, n_trees, n_classes, n_features
    out = struct.pack("<4I", 0x54444652, len(forest), n_classes, n_features)
    for tree in forest:
        out += struct.pack("<I", len(tree))
        for node in tree:
            if node.feature == -1:
                # leaf
                out += struct.pack("<hhii", -1, 0, -1, -1)
                out += node.counts.astype("<i4").tobytes()
            else:
                out += struct.pack("<hhii", node.feature, node.threshold, node.left, node.right)
                out += np.zeros(n_classes, dtype=np.int32).astype("<i4").tobytes()
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    tune_n = int(n * TUNE_FRAC)
    X_tr, X_te = X[:-tune_n], X[-tune_n:]
    y_tr, y_te = y[:-tune_n], y[-tune_n:]

    best_acc, best_params = -1.0, None
    for n_trees in GRID['n_trees']:
        for max_depth in GRID['max_depth']:
            for min_leaf in GRID['min_leaf']:
                forest = train_forest(X_tr, y_tr, n_trees, max_depth, min_leaf, C, SEED)
                # evaluate on tune
                correct = 0
                for xi, yi in zip(X_te, y_te):
                    votes = np.zeros(C, dtype=np.int32)
                    for tree in forest:
                        idx = 0
                        while tree[idx].feature != -1:
                            node = tree[idx]
                            if xi[node.feature] <= node.threshold:
                                idx = node.left
                            else:
                                idx = node.right
                        votes += tree[idx].counts
                    pred = np.argmax(votes)
                    if pred == yi:
                        correct += 1
                acc = correct / len(y_te)
                if acc > best_acc:
                    best_acc, best_params = acc, (n_trees, max_depth, min_leaf)
    print(f"Best tune acc: {best_acc:.4f} params: {best_params}", file=sys.stderr)

    # Retrain on full data
    forest = train_forest(X, y, *best_params, C, SEED)
    open(sys.argv[4], "wb").write(forest_to_bytes(forest, C, d))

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
    int16_t feature;
    int16_t threshold;
    int32_t left;
    int32_t right;
    int32_t counts[10];
} Node;

typedef struct {
    uint32_t n_nodes;
    Node *nodes;
} Tree;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    uint32_t *hdr = (uint32_t *)w;
    if (nw < 16 || hdr[0] != 0x54444652) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t n_trees = hdr[1], n_classes = hdr[2], n_features = hdr[3];
    if (n_classes != 10 || n_features != 64) { fprintf(stderr, "bad header\n"); return 3; }
    unsigned char *p = w + 16;
    Tree *forest = malloc(n_trees * sizeof(Tree));
    for (uint32_t t = 0; t < n_trees; t++) {
        if (p + 4 > w + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        forest[t].n_nodes = *(uint32_t *)p; p += 4;
        forest[t].nodes = (Node *)p;
        p += forest[t].n_nodes * 52;
    }
    if (p != w + nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int32_t votes[10];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != n_features) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, n_features); return 3; }
        memset(votes, 0, sizeof(votes));
        for (uint32_t t = 0; t < n_trees; t++) {
            uint32_t idx = 0;
            while (1) {
                Node *node = &forest[t].nodes[idx];
                if (node->feature == -1) {
                    for (int c = 0; c < n_classes; c++) votes[c] += node->counts[c];
                    break;
                }
                if (xi[node->feature] <= node->threshold) idx = node->left;
                else idx = node->right;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < n_classes; c++) if (votes[c] > votes[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```