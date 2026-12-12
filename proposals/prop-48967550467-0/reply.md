```hypothesis
Family: label-rf (random forest of small decision trees). 
Why: Optdigits has 64 low-cardinality ordinal features; shallow trees capture non-linear pixel interactions that linear models miss, while remaining extremely fast at inference (only a few dozen integer comparisons per tree). A forest of 10 trees with depth ≤4 should exceed label-linear's 0.961 accuracy at lower CPU cost because each item requires only ~40 feature comparisons vs. 640 multiply-adds.
Failure signal: If dev accuracy ≤0.961 or Ir/item ≥5000, the model does not improve on label-linear.
```

```python
"""Random forest for fixed-size byte items (label-rf).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x52465354, n_trees, n_features, n_classes, then per tree:
  n_nodes (int32), then n_nodes * (feature:uint8, threshold:uint8, left:int32, right:int32, leaf_class:uint8).
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all data."""
import json, math, struct, sys
import numpy as np

SEED = 1
GRID = {"n_trees": [10, 20, 30], "max_depth": [3, 4, 5]}


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


class Tree:
    __slots__ = ("feat", "thresh", "left", "right", "leaf_class")
    def __init__(self):
        self.feat = []
        self.thresh = []
        self.left = []
        self.right = []
        self.leaf_class = []

    def add_node(self, feat, thresh, left, right, leaf_class):
        self.feat.append(feat)
        self.thresh.append(thresh)
        self.left.append(left)
        self.right.append(right)
        self.leaf_class.append(leaf_class)

    def n_nodes(self):
        return len(self.feat)

    def to_bytes(self):
        # pack each node: B B i i B (12 bytes per node)
        arr = bytearray()
        for i in range(self.n_nodes()):
            arr += struct.pack("<BBiiB", self.feat[i], self.thresh[i],
                               self.left[i], self.right[i], self.leaf_class[i])
        return arr


def gini(y, n_classes):
    if len(y) == 0:
        return 0.0
    counts = np.bincount(y, minlength=n_classes)
    probs = counts / len(y)
    return 1.0 - np.sum(probs * probs)


def best_split(X, y, n_classes, rng, max_features):
    n_samples, n_features = X.shape
    if n_samples < 2:
        return None, None
    feat_idx = rng.choice(n_features, size=min(max_features, n_features), replace=False)
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    for f in feat_idx:
        vals = np.unique(X[:, f])
        if len(vals) <= 1:
            continue
        # try thresholds between unique values
        for t in (vals[:-1] + vals[1:]) / 2:
            left_mask = X[:, f] <= t
            if not np.any(left_mask) or not np.any(~left_mask):
                continue
            g = (np.sum(left_mask) * gini(y[left_mask], n_classes) +
                 np.sum(~left_mask) * gini(y[~left_mask], n_classes)) / n_samples
            if g < best_gini:
                best_gini = g
                best_feat = f
                best_thresh = t
    return (best_feat, best_thresh) if best_feat != -1 else (None, None)


def build_tree(X, y, depth, max_depth, n_classes, rng, max_features, tree):
    node_idx = tree.n_nodes()
    # check stopping criteria
    if depth >= max_depth or len(np.unique(y)) == 1:
        leaf_class = np.bincount(y, minlength=n_classes).argmax()
        tree.add_node(0, 0, -1, -1, leaf_class)
        return node_idx
    feat, thresh = best_split(X, y, n_classes, rng, max_features)
    if feat is None:
        leaf_class = np.bincount(y, minlength=n_classes).argmax()
        tree.add_node(0, 0, -1, -1, leaf_class)
        return node_idx
    left_mask = X[:, feat] <= thresh
    # add internal node (children will be filled recursively)
    tree.add_node(feat, int(np.floor(thresh)), -1, -1, 0)  # placeholder children
    left_idx = build_tree(X[left_mask], y[left_mask], depth+1, max_depth, n_classes, rng, max_features, tree)
    right_idx = build_tree(X[~left_mask], y[~left_mask], depth+1, max_depth, n_classes, rng, max_features, tree)
    tree.left[node_idx] = left_idx
    tree.right[node_idx] = right_idx
    return node_idx


def train_forest(X, y, n_trees, max_depth, n_classes, rng):
    trees = []
    n_samples, n_features = X.shape
    max_features = max(1, int(math.sqrt(n_features)))
    for t in range(n_trees):
        # bootstrap sample
        idx = rng.integers(0, n_samples, n_samples)
        X_bs, y_bs = X[idx], y[idx]
        tree = Tree()
        build_tree(X_bs, y_bs, 0, max_depth, n_classes, rng, max_features, tree)
        trees.append(tree)
    return trees


def predict_forest(trees, x):
    votes = np.zeros(10, dtype=np.int32)
    for tree in trees:
        node = 0
        while tree.left[node] != -1:
            if x[tree.feat[node]] <= tree.thresh[node]:
                node = tree.left[node]
            else:
                node = tree.right[node]
        votes[tree.leaf_class[node]] += 1
    return votes.argmax()


def evaluate(trees, X, y):
    correct = 0
    for i in range(len(y)):
        if predict_forest(trees, X[i]) == y[i]:
            correct += 1
    return correct / len(y)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_classes = card["classes"]
    n_samples = len(y)
    # split: last 20% for tuning
    split = int(0.8 * n_samples)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    best_acc = -1.0
    best_params = None
    base_rng = np.random.default_rng(SEED)
    for n_trees in GRID["n_trees"]:
        for max_depth in GRID["max_depth"]:
            rng = np.random.default_rng(base_rng.integers(2**32))
            trees = train_forest(X_train, y_train, n_trees, max_depth, n_classes, rng)
            acc = evaluate(trees, X_val, y_val)
            if acc > best_acc:
                best_acc = acc
                best_params = (n_trees, max_depth)
    # retrain on all data with best params
    n_trees, max_depth = best_params
    rng = np.random.default_rng(SEED)
    trees = train_forest(X, y, n_trees, max_depth, n_classes, rng)

    # write weights
    magic = 0x52465354  # "RFST"
    n_features = X.shape[1]
    out = struct.pack("<Iiii", magic, n_trees, n_features, n_classes)
    for tree in trees:
        out += struct.pack("<i", tree.n_nodes())
        out += tree.to_bytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Random forest inference for label-rf: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class index.
 * Weights format: magic 0x52465354, n_trees (int32), n_features (int32), n_classes (int32),
 *   then per tree: n_nodes (int32), then n_nodes * (feature:uint8, threshold:uint8, left:int32, right:int32, leaf_class:uint8). */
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
    uint8_t feat;
    uint8_t thresh;
    int32_t left;
    int32_t right;
    uint8_t leaf_class;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x52465354) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t *hdr = (int32_t *)(wb + 4);
    int n_trees = hdr[0];
    int n_features = hdr[1];
    int n_classes = hdr[2];
    if (n_trees <= 0 || n_features != 64 || n_classes != 10) { fprintf(stderr, "bad header\n"); return 3; }

    // parse trees
    Node **trees = malloc(n_trees * sizeof(Node*));
    int32_t *n_nodes_arr = malloc(n_trees * sizeof(int32_t));
    unsigned char *p = wb + 16;
    unsigned char *end = wb + nw;
    for (int t = 0; t < n_trees; t++) {
        if (p + 4 > end) { fprintf(stderr, "truncated weights\n"); return 3; }
        int32_t n_nodes = *(int32_t*)p; p += 4;
        if (n_nodes <= 0) { fprintf(stderr, "bad n_nodes\n"); return 3; }
        size_t tree_bytes = (size_t)n_nodes * sizeof(Node);
        if (p + tree_bytes > end) { fprintf(stderr, "truncated weights\n"); return 3; }
        trees[t] = (Node*)p;
        n_nodes_arr[t] = n_nodes;
        p += tree_bytes;
    }
    if (p != end) { fprintf(stderr, "extra bytes in weights\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != n_features) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, n_features); return 3; }
        int votes[10] = {0};
        for (int t = 0; t < n_trees; t++) {
            int node = 0;
            while (trees[t][node].left != -1) {
                if (xi[trees[t][node].feat] <= trees[t][node].thresh)
                    node = trees[t][node].left;
                else
                    node = trees[t][node].right;
            }
            votes[trees[t][node].leaf_class]++;
        }
        int best = 0;
        for (int c = 1; c < 10; c++) if (votes[c] > votes[best]) best = c;
        unsigned char out = (unsigned char)best;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```