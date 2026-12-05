```hypothesis
Family: label-rf (Random Forest). Random forests excel on small tabular vision tasks like optdigits, capturing non-linear pixel interactions that linear models miss. With 20 trees of depth 10, we expect ~0.97 dev accuracy (beating label-linear's 0.9613) at ~200 comparisons/item (far below label-linear's 5058 Ir/item). Failure: dev accuracy ≤ 0.9613 or inference cost ≥ label-linear.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 12345
# Hyperparameter grid for tuning split (last 20% of train.in)
GRID = {
    "n_trees": [10, 20, 30],
    "max_depth": [5, 10, 15],
    "max_features": [4, 8, 16],
}
MIN_SAMPLES_SPLIT = 2
MIN_SAMPLES_LEAF = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class Node:
    __slots__ = ("is_leaf", "feature", "threshold", "left", "right", "pred_class")
    def __init__(self, is_leaf, feature=0, threshold=0, left=-1, right=-1, pred_class=0):
        self.is_leaf = is_leaf
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.pred_class = pred_class

def gini(y, classes=10):
    if len(y) == 0: return 0.0
    counts = np.bincount(y, minlength=classes)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, feat_indices, rng, classes=10):
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    n = len(y)
    for f in feat_indices:
        vals = X[:, f]
        uniq = np.unique(vals)
        if len(uniq) <= 1: continue
        # try thresholds between unique values
        for thresh in uniq[:-1]:
            left_mask = vals <= thresh
            right_mask = ~left_mask
            if left_mask.sum() < MIN_SAMPLES_LEAF or right_mask.sum() < MIN_SAMPLES_LEAF:
                continue
            g = (left_mask.sum() * gini(y[left_mask], classes) +
                 right_mask.sum() * gini(y[right_mask], classes)) / n
            if g < best_gini:
                best_gini = g
                best_feat = f
                best_thresh = thresh
    return best_feat, best_thresh, best_gini

def build_tree(X, y, indices, depth, max_depth, max_features, rng, classes=10, nodes=None):
    if nodes is None: nodes = []
    n = len(indices)
    # stopping criteria
    if depth >= max_depth or n < MIN_SAMPLES_SPLIT or len(np.unique(y[indices])) == 1:
        pred = np.bincount(y[indices], minlength=classes).argmax()
        nodes.append(Node(is_leaf=1, pred_class=int(pred)))
        return len(nodes) - 1
    # random feature subset
    feat_indices = rng.choice(X.shape[1], size=max_features, replace=False)
    feat, thresh, _ = best_split(X[indices], y[indices], feat_indices, rng, classes)
    if feat == -1:
        pred = np.bincount(y[indices], minlength=classes).argmax()
        nodes.append(Node(is_leaf=1, pred_class=int(pred)))
        return len(nodes) - 1
    left_mask = X[indices, feat] <= thresh
    right_mask = ~left_mask
    left_idx = indices[left_mask]
    right_idx = indices[right_mask]
    node_idx = len(nodes)
    nodes.append(Node(is_leaf=0, feature=feat, threshold=thresh, left=-1, right=-1))
    left_child = build_tree(X, y, left_idx, depth+1, max_depth, max_features, rng, classes, nodes)
    right_child = build_tree(X, y, right_idx, depth+1, max_depth, max_features, rng, classes, nodes)
    nodes[node_idx].left = left_child
    nodes[node_idx].right = right_child
    return node_idx

def train_forest(X, y, n_trees, max_depth, max_features, rng, classes=10):
    n = X.shape[0]
    trees = []
    for t in range(n_trees):
        # bootstrap sample
        boot_idx = rng.choice(n, size=n, replace=True)
        nodes = []
        root = build_tree(X, y, boot_idx, 0, max_depth, max_features, rng, classes, nodes)
        trees.append((root, nodes))
    return trees

def predict_forest(trees, x, classes=10):
    votes = np.zeros(classes, dtype=np.int32)
    for root, nodes in trees:
        idx = root
        while True:
            node = nodes[idx]
            if node.is_leaf:
                votes[node.pred_class] += 1
                break
            if x[node.feature] <= node.threshold:
                idx = node.left
            else:
                idx = node.right
    return votes.argmax()

def evaluate(trees, X, y):
    correct = 0
    for i in range(X.shape[0]):
        if predict_forest(trees, X[i]) == y[i]:
            correct += 1
    return correct / X.shape[0]

def serialize_forest(trees, n_features, n_classes, max_depth, max_features, n_trees):
    # header: magic, n_trees, n_classes, n_features, max_depth, max_features
    header = struct.pack("<6I", 0x52465354, n_trees, n_classes, n_features, max_depth, max_features)
    body = bytearray()
    for root, nodes in trees:
        body += struct.pack("<I", len(nodes))
        for node in nodes:
            if node.is_leaf:
                # is_leaf=1, pred_class, padding 2 bytes, left/right = -1
                body += struct.pack("<BBBBii", 1, node.pred_class, 0, 0, -1, -1)
            else:
                body += struct.pack("<BBBBii", 0, node.feature, node.threshold, 0, node.left, node.right)
    return header + body

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    best_acc = -1.0
    best_cfg = None
    best_trees = None
    for n_trees in GRID["n_trees"]:
        for max_depth in GRID["max_depth"]:
            for max_features in GRID["max_features"]:
                rng = np.random.default_rng(SEED + n_trees * 1000 + max_depth * 100 + max_features)
                trees = train_forest(X_train, y_train, n_trees, max_depth, max_features, rng, card["classes"])
                acc = evaluate(trees, X_tune, y_tune)
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = (n_trees, max_depth, max_features)
                    best_trees = trees
    print(f"Best config: {best_cfg}, tune acc: {best_acc:.4f}", file=sys.stderr)
    # Retrain on full data with best config
    n_trees, max_depth, max_features = best_cfg
    rng = np.random.default_rng(SEED + n_trees * 1000 + max_depth * 100 + max_features)
    trees = train_forest(X, y, n_trees, max_depth, max_features, rng, card["classes"])
    blob = serialize_forest(trees, card["input"]["bytes"], card["classes"], max_depth, max_features, n_trees)
    open(sys.argv[4], "wb").write(blob)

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
    uint8_t pred_class;
    int32_t left;
    int32_t right;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x52465354) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_trees = hdr[1], n_classes = hdr[2], n_features = hdr[3], max_depth = hdr[4], max_features = hdr[5];
    if (n_trees <= 0 || n_classes != 10 || n_features != 64) { fprintf(stderr, "bad header values\n"); return 3; }

    unsigned char *p = wb + 24;
    long remaining = nw - 24;
    Node **trees = malloc(n_trees * sizeof(Node *));
    int *tree_nnodes = malloc(n_trees * sizeof(int));
    int *tree_root = malloc(n_trees * sizeof(int));

    for (int t = 0; t < n_trees; t++) {
        if (remaining < 4) { fprintf(stderr, "truncated weights\n"); return 3; }
        int nnodes = *(int32_t *)p; p += 4; remaining -= 4;
        if (remaining < (long)nnodes * 12) { fprintf(stderr, "truncated weights\n"); return 3; }
        trees[t] = (Node *)p;
        tree_nnodes[t] = nnodes;
        tree_root[t] = 0; // root is always first node in our serialization
        p += nnodes * 12;
        remaining -= nnodes * 12;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int *votes = calloc(n_classes, sizeof(int));
    unsigned char pred;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)n_features) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, n_features); return 3; }
        memset(votes, 0, n_classes * sizeof(int));
        for (int t = 0; t < n_trees; t++) {
            int idx = tree_root[t];
            while (1) {
                Node *node = &trees[t][idx];
                if (node->is_leaf) {
                    votes[node->pred_class]++;
                    break;
                }
                if (xi[node->feature] <= node->threshold)
                    idx = node->left;
                else
                    idx = node->right;
            }
        }
        pred = 0;
        for (int c = 1; c < n_classes; c++)
            if (votes[c] > votes[pred]) pred = c;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```