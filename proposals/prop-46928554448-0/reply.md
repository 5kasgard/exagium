```hypothesis
We propose a "label-rf" family (Random Forest). Random forests handle ordinal pixel features well, capture non-linear interactions, and are robust to noise. A small forest (10-30 trees, depth 10-15) should exceed label-linear's 0.9613 accuracy on optdigits while keeping inference fast (a few hundred instructions/item). If dev accuracy does not reach 0.965, the added complexity is not justified.
```
```python
"""Random Forest for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
# Hyperparameter grid for tuning (last 20% of train.in)
GRID = {
    'n_trees': [10, 20, 30],
    'max_depth': [8, 12, 16],
    'min_samples_split': [2, 5, 10],
    'max_features': [8, 16, 32]  # sqrt(64)=8, up to half
}

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class DecisionTree:
    __slots__ = ('nodes', 'n_classes')
    def __init__(self, n_classes):
        self.nodes = []  # each node: (is_leaf, class_counts, feat, thresh, left, right)
        self.n_classes = n_classes

    def fit(self, X, y, max_depth, min_samples_split, max_features, rng):
        n_samples, n_features = X.shape
        feat_indices = rng.choice(n_features, max_features, replace=False)
        self._build(0, np.arange(n_samples), X, y, feat_indices, 0, max_depth, min_samples_split, rng)

    def _build(self, node_idx, idxs, X, y, feat_indices, depth, max_depth, min_samples_split, rng):
        n = len(idxs)
        class_counts = np.bincount(y[idxs], minlength=self.n_classes)
        # stopping criteria
        if depth >= max_depth or n < min_samples_split or np.all(class_counts[:-1] == 0):
            self.nodes.append((1, class_counts, 0, 0, 0, 0))
            return
        # find best split
        best_gini = 1.0
        best_feat = -1
        best_thresh = -1
        best_left = best_right = None
        for f in feat_indices:
            vals = X[idxs, f]
            unique = np.unique(vals)
            if len(unique) <= 1:
                continue
            # try thresholds between unique values
            for thresh in unique[:-1]:
                left_mask = vals <= thresh
                right_mask = ~left_mask
                if not left_mask.any() or not right_mask.any():
                    continue
                left_y = y[idxs[left_mask]]
                right_y = y[idxs[right_mask]]
                left_counts = np.bincount(left_y, minlength=self.n_classes)
                right_counts = np.bincount(right_y, minlength=self.n_classes)
                left_n = left_counts.sum()
                right_n = right_counts.sum()
                gini_left = 1.0 - np.sum((left_counts / left_n) ** 2)
                gini_right = 1.0 - np.sum((right_counts / right_n) ** 2)
                gini = (left_n * gini_left + right_n * gini_right) / n
                if gini < best_gini:
                    best_gini = gini
                    best_feat = f
                    best_thresh = thresh
                    best_left = idxs[left_mask]
                    best_right = idxs[right_mask]
        if best_feat == -1:
            self.nodes.append((1, class_counts, 0, 0, 0, 0))
            return
        # internal node
        left_idx = len(self.nodes) + 1  # placeholder, will be updated after left subtree built
        self.nodes.append((0, None, best_feat, best_thresh, left_idx, 0))  # right index to be filled later
        # build left subtree
        self._build(left_idx, best_left, X, y, feat_indices, depth+1, max_depth, min_samples_split, rng)
        right_idx = len(self.nodes)
        self.nodes[node_idx] = (0, None, best_feat, best_thresh, left_idx, right_idx)
        # build right subtree
        self._build(right_idx, best_right, X, y, feat_indices, depth+1, max_depth, min_samples_split, rng)

    def predict_leaf_counts(self, x):
        """Return class counts at leaf for a single sample x (1D array)."""
        node_idx = 0
        while True:
            is_leaf, counts, feat, thresh, left, right = self.nodes[node_idx]
            if is_leaf:
                return counts
            if x[feat] <= thresh:
                node_idx = left
            else:
                node_idx = right

def train_forest(X, y, n_trees, max_depth, min_samples_split, max_features, rng):
    n_samples = X.shape[0]
    trees = []
    for _ in range(n_trees):
        # bootstrap sample
        boot_idx = rng.choice(n_samples, n_samples, replace=True)
        tree = DecisionTree(10)
        tree.fit(X[boot_idx], y[boot_idx], max_depth, min_samples_split, max_features, rng)
        trees.append(tree)
    return trees

def predict_forest(trees, X):
    n_samples = X.shape[0]
    votes = np.zeros((n_samples, 10), dtype=np.int32)
    for tree in trees:
        for i in range(n_samples):
            counts = tree.predict_leaf_counts(X[i])
            votes[i] += counts
    return np.argmax(votes, axis=1)

def serialize_forest(trees, n_features, n_classes, out_path):
    magic = 0x52464C31  # 'RFL1'
    n_trees = len(trees)
    header = struct.pack("<4I", magic, n_trees, n_classes, n_features)
    chunks = [header]
    for tree in trees:
        nodes = tree.nodes
        n_nodes = len(nodes)
        chunks.append(struct.pack("<I", n_nodes))
        for node in nodes:
            is_leaf, counts, feat, thresh, left, right = node
            if is_leaf:
                chunks.append(struct.pack("<B", 1))
                chunks.append(struct.pack("<10i", *counts))
            else:
                chunks.append(struct.pack("<B", 0))
                chunks.append(struct.pack("<BBI", feat, thresh, left))
                chunks.append(struct.pack("<I", right))
    with open(out_path, "wb") as f:
        f.write(b"".join(chunks))

def main():
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)

    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # tuning split: last 20% in file order
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    best_acc = -1.0
    best_params = None
    for n_trees in GRID['n_trees']:
        for max_depth in GRID['max_depth']:
            for min_samples_split in GRID['min_samples_split']:
                for max_features in GRID['max_features']:
                    trees = train_forest(X_train, y_train, n_trees, max_depth,
                                         min_samples_split, max_features, rng)
                    pred = predict_forest(trees, X_tune)
                    acc = (pred == y_tune).mean()
                    if acc > best_acc:
                        best_acc = acc
                        best_params = (n_trees, max_depth, min_samples_split, max_features)

    print(f"Best tuning acc: {best_acc:.4f} with params {best_params}", file=sys.stderr)
    n_trees, max_depth, min_samples_split, max_features = best_params
    final_trees = train_forest(X, y, n_trees, max_depth, min_samples_split, max_features, rng)
    serialize_forest(final_trees, d, C, sys.argv[4])

if __name__ == "__main__":
    main()
```
```c
/* Random Forest inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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
    union {
        int32_t counts[10];
        struct {
            uint8_t feat;
            uint8_t thresh;
            uint32_t left;
            uint32_t right;
        } split;
    } u;
} Node;

typedef struct {
    uint32_t n_nodes;
    Node *nodes;
} Tree;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x52464C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t n_trees = hdr[1], n_classes = hdr[2], n_features = hdr[3];
    if (n_classes != 10 || n_features != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }

    unsigned char *ptr = wb + 16;
    unsigned char *end = wb + nw;
    Tree *trees = malloc(n_trees * sizeof(Tree));
    for (uint32_t t = 0; t < n_trees; t++) {
        if (ptr + 4 > end) { fprintf(stderr, "truncated weights\n"); return 3; }
        uint32_t n_nodes = *(uint32_t *)ptr; ptr += 4;
        if (ptr + n_nodes * sizeof(Node) > end) { fprintf(stderr, "truncated weights\n"); return 3; }
        trees[t].n_nodes = n_nodes;
        trees[t].nodes = (Node *)ptr;
        ptr += n_nodes * sizeof(Node);
    }
    if (ptr != end) { fprintf(stderr, "extra bytes in weights\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int32_t votes[10];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != n_features) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, n_features); return 3; }
        memset(votes, 0, sizeof(votes));
        for (uint32_t t = 0; t < n_trees; t++) {
            Node *nodes = trees[t].nodes;
            uint32_t node_idx = 0;
            while (1) {
                Node *nd = &nodes[node_idx];
                if (nd->is_leaf) {
                    for (int c = 0; c < 10; c++) votes[c] += nd->u.counts[c];
                    break;
                } else {
                    if (xi[nd->u.split.feat] <= nd->u.split.thresh)
                        node_idx = nd->u.split.left;
                    else
                        node_idx = nd->u.split.right;
                }
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < 10; c++) if (votes[c] > votes[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```