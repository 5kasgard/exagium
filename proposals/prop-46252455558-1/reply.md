```hypothesis
Family: label-forest (random forest of small decision trees).  
Why: Optdigits pixels have local interactions (strokes) that axis-aligned splits capture well; a forest of 5–10 trees with depth ≤15 adds non-linearity while staying fast (only integer comparisons).  
Failure sign: If dev accuracy ≤0.9613, the problem is more linearly separable than expected or the forest overfits the small training set.
```

```python
"""label-forest: random forest for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Trains an ensemble of CART trees with bootstrap sampling and feature subsampling.
Hyperparameters (n_trees, max_depth) chosen on last 20% of train.in, then retrained on all train.
Exported as flat binary: magic, d, C, n_trees, then per tree: n_nodes, nodes (left, right, feature, threshold, leaf_class)."""
import json, math, struct, sys
import numpy as np

SEED = 1
# Hyperparameter grid for tuning
N_TREES_GRID = [5, 10, 20]
MAX_DEPTH_GRID = [5, 10, 15, 20]
MIN_SAMPLES_LEAF = 5
FEATURE_SUBSAMPLE_RATIO = 0.5  # sqrt(d) ~ 8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class DecisionTree:
    def __init__(self, max_depth, min_samples_leaf, feature_subset_size, rng):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.feature_subset_size = feature_subset_size
        self.rng = rng
        self.nodes = []  # each node: (left, right, feature, threshold, leaf_class)
    
    def _gini(self, y):
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        p = counts / len(y)
        return 1.0 - np.sum(p * p)
    
    def _best_split(self, X, y, feature_indices):
        best_gini = float('inf')
        best_feat = -1
        best_thr = -1
        parent_gini = self._gini(y)
        n = len(y)
        for feat in feature_indices:
            vals = X[:, feat]
            # thresholds are midpoints between 0..16 -> 0.5 .. 15.5, we use integer threshold t meaning <= t
            for t in range(16):  # 0..15
                left_mask = vals <= t
                right_mask = ~left_mask
                n_left = np.sum(left_mask)
                n_right = n - n_left
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue
                gini_left = self._gini(y[left_mask])
                gini_right = self._gini(y[right_mask])
                weighted_gini = (n_left * gini_left + n_right * gini_right) / n
                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feat = feat
                    best_thr = t
        if best_gini < parent_gini - 1e-12:
            return best_feat, best_thr
        return None, None
    
    def _build(self, X, y, depth):
        node_idx = len(self.nodes)
        # placeholder, will fill after children are built
        self.nodes.append(None)
        # stopping criteria
        if depth >= self.max_depth or len(y) < 2 * self.min_samples_leaf or self._gini(y) == 0.0:
            leaf_class = np.argmax(np.bincount(y, minlength=10))
            self.nodes[node_idx] = (-1, -1, 0, 0, int(leaf_class))
            return node_idx
        # feature subsampling
        n_features = X.shape[1]
        feat_indices = self.rng.choice(n_features, size=self.feature_subset_size, replace=False)
        feat, thr = self._best_split(X, y, feat_indices)
        if feat is None:
            leaf_class = np.argmax(np.bincount(y, minlength=10))
            self.nodes[node_idx] = (-1, -1, 0, 0, int(leaf_class))
            return node_idx
        left_mask = X[:, feat] <= thr
        right_mask = ~left_mask
        left_idx = self._build(X[left_mask], y[left_mask], depth + 1)
        right_idx = self._build(X[right_mask], y[right_mask], depth + 1)
        self.nodes[node_idx] = (left_idx, right_idx, feat, thr, 0)
        return node_idx
    
    def fit(self, X, y):
        self.nodes = []
        self._build(X, y, 0)
        return self
    
    def predict_one(self, x):
        idx = 0
        while True:
            left, right, feat, thr, leaf_class = self.nodes[idx]
            if left == -1:
                return leaf_class
            if x[feat] <= thr:
                idx = left
            else:
                idx = right

def train_forest(X, y, n_trees, max_depth, min_samples_leaf, feature_subset_size, rng):
    trees = []
    n = len(y)
    for i in range(n_trees):
        tree_rng = np.random.default_rng(SEED + 1000 * i)
        # bootstrap sample
        idx = tree_rng.choice(n, size=n, replace=True)
        tree = DecisionTree(max_depth, min_samples_leaf, feature_subset_size, tree_rng)
        tree.fit(X[idx], y[idx])
        trees.append(tree)
    return trees

def evaluate_forest(trees, X, y):
    correct = 0
    for xi, yi in zip(X, y):
        votes = np.zeros(10, dtype=np.int32)
        for tree in trees:
            c = tree.predict_one(xi)
            votes[c] += 1
        pred = np.argmax(votes)
        if pred == yi:
            correct += 1
    return correct / len(y)

def serialize_forest(trees, d, C):
    # magic "FORE" = 0x464F5245
    out = struct.pack("<4i", 0x464F5245, d, C, len(trees))
    for tree in trees:
        nodes = tree.nodes
        out += struct.pack("<i", len(nodes))
        for left, right, feat, thr, leaf_class in nodes:
            out += struct.pack("<iiBBB", left, right, feat, thr, leaf_class)
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(y)
    # tuning split: last 20%
    tune_size = int(0.2 * n)
    train_X, train_y = X[:-tune_size], y[:-tune_size]
    tune_X, tune_y = X[-tune_size:], y[-tune_size:]
    
    feature_subset_size = max(1, int(d * FEATURE_SUBSAMPLE_RATIO))
    rng = np.random.default_rng(SEED)
    
    best_acc = -1.0
    best_params = None
    best_trees = None
    
    for n_trees in N_TREES_GRID:
        for max_depth in MAX_DEPTH_GRID:
            trees = train_forest(train_X, train_y, n_trees, max_depth, MIN_SAMPLES_LEAF, feature_subset_size, rng)
            acc = evaluate_forest(trees, tune_X, tune_y)
            if acc > best_acc:
                best_acc = acc
                best_params = (n_trees, max_depth)
                best_trees = trees
    
    # retrain on full data with best params
    n_trees, max_depth = best_params
    final_trees = train_forest(X, y, n_trees, max_depth, MIN_SAMPLES_LEAF, feature_subset_size, rng)
    
    weights = serialize_forest(final_trees, d, C)
    open(sys.argv[4], "wb").write(weights)

if __name__ == "__main__":
    main()
```

```c
/* label-forest inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class (majority vote over trees). */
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
    int32_t left;
    int32_t right;
    uint8_t feature;
    uint8_t threshold;
    uint8_t leaf_class;
} Node;

typedef struct {
    int32_t n_nodes;
    Node *nodes;
} Tree;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x464F5245) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t d = *(int32_t*)(wb + 4);
    int32_t C = *(int32_t*)(wb + 8);
    int32_t n_trees = *(int32_t*)(wb + 12);
    if (d != 64 || C != 10 || n_trees <= 0) { fprintf(stderr, "bad weights header\n"); return 3; }
    
    Tree *trees = calloc(n_trees, sizeof(Tree));
    unsigned char *ptr = wb + 16;
    unsigned char *end = wb + nw;
    for (int t = 0; t < n_trees; t++) {
        if (ptr + 4 > end) { fprintf(stderr, "truncated weights\n"); return 3; }
        trees[t].n_nodes = *(int32_t*)ptr; ptr += 4;
        if (trees[t].n_nodes <= 0) { fprintf(stderr, "bad n_nodes\n"); return 3; }
        trees[t].nodes = (Node*)ptr;
        size_t node_bytes = trees[t].n_nodes * sizeof(Node);
        if (ptr + node_bytes > end) { fprintf(stderr, "truncated weights\n"); return 3; }
        ptr += node_bytes;
    }
    if (ptr != end) { fprintf(stderr, "extra bytes in weights\n"); return 3; }
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    uint32_t k;
    for (long i = 0; i < N; i++) {
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int votes[10] = {0};
        for (int t = 0; t < n_trees; t++) {
            int idx = 0;
            while (1) {
                Node nd = trees[t].nodes[idx];
                if (nd.left == -1) {
                    votes[nd.leaf_class]++;
                    break;
                }
                if (xi[nd.feature] <= nd.threshold)
                    idx = nd.left;
                else
                    idx = nd.right;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < 10; c++)
            if (votes[c] > votes[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```