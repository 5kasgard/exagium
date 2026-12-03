```hypothesis
The label-rf family trains a random forest of shallow decision trees (max depth 10–20) directly on the 64 raw pixel counts (0–16). Trees naturally handle ordinal features and local spatial correlations in 8×8 digits, capturing non‑linear interactions that a linear model misses. With a modest number of trees (10–30) inference requires only a few hundred integer comparisons per sample, keeping CPU cost low. If dev accuracy does not exceed label‑linear’s 0.9613, the linear model already captures most of the signal or the forest overfits the small training set.
```

```python
"""label-rf: Random Forest for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
TUNE_FRAC = 0.2

# Hyperparameter grid for tuning
N_TREES_LIST = [10, 20, 30]
MAX_DEPTH_LIST = [10, 15, 20]
MIN_SAMPLES_SPLIT_LIST = [2, 5, 10]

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

class BuildNode:
    __slots__ = ('depth', 'indices', 'is_leaf', 'feature', 'threshold',
                 'left', 'right', 'class_label')
    def __init__(self, depth, indices):
        self.depth = depth
        self.indices = indices
        self.is_leaf = False
        self.feature = 0
        self.threshold = 0
        self.left = None
        self.right = None
        self.class_label = 0

def build_tree(X, y, max_depth, min_samples_split, n_features, rng, node):
    idx = node.indices
    if (node.depth >= max_depth or
        len(idx) < min_samples_split or
        np.all(y[idx] == y[idx[0]])):
        node.is_leaf = True
        node.class_label = int(np.bincount(y[idx]).argmax())
        return

    n_feats = X.shape[1]
    feat_subset = rng.choice(n_feats, size=n_features, replace=False)
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1

    for f in feat_subset:
        vals = X[idx, f]
        for t in range(16):          # thresholds 0..15
            left_mask = vals <= t
            right_mask = ~left_mask
            n_left = left_mask.sum()
            n_right = right_mask.sum()
            if n_left == 0 or n_right == 0:
                continue
            g = (n_left * gini(y[idx[left_mask]]) +
                 n_right * gini(y[idx[right_mask]])) / len(idx)
            if g < best_gini:
                best_gini = g
                best_feat = f
                best_thresh = t

    if best_feat == -1:
        node.is_leaf = True
        node.class_label = int(np.bincount(y[idx]).argmax())
        return

    node.feature = best_feat
    node.threshold = best_thresh
    left_idx = idx[vals <= best_thresh]
    right_idx = idx[vals > best_thresh]
    node.left = BuildNode(node.depth + 1, left_idx)
    node.right = BuildNode(node.depth + 1, right_idx)
    build_tree(X, y, max_depth, min_samples_split, n_features, rng, node.left)
    build_tree(X, y, max_depth, min_samples_split, n_features, rng, node.right)

def tree_to_bfs(root):
    """Convert a BuildNode tree to a list of nodes in BFS order.
    Each node is a tuple: (is_leaf, feature, threshold, left, right, class_label)"""
    nodes = []
    queue = [root]
    for nd in queue:
        if nd.is_leaf:
            nodes.append((1, 0, 0, -1, -1, nd.class_label))
        else:
            # placeholder for children indices; will be filled after we know positions
            nodes.append((0, nd.feature, nd.threshold, -1, -1, 0))
            queue.append(nd.left)
            queue.append(nd.right)
    # Now fill left/right indices
    for i, nd in enumerate(nodes):
        if not nd[0]:
            left_idx = nodes.index((0, nd[1], nd[2], -1, -1, 0), i+1) if nd[3]==-1 else None
            # Actually we can just use the order we appended: left child is at i+1? Not exactly.
            # Better: during BFS we know the order. We'll do a second pass with a mapping.
    # Simpler: do BFS and assign indices as we go.
    nodes = []
    idx_map = {}
    queue = [(root, 0)]
    while queue:
        nd, parent_idx = queue.pop(0)
        if nd.is_leaf:
            nodes.append((1, 0, 0, -1, -1, nd.class_label))
        else:
            left_idx = len(nodes) + 1
            right_idx = left_idx + 1  # not correct if left subtree has more than one node
            # We need to know the size of left subtree. Let's do a recursive BFS with index assignment.
            pass
    # Instead, let's do a standard BFS that records nodes in order and uses a list of children.
    # We'll do a non-recursive BFS that builds the list and a separate list of children indices.
    nodes = []
    children = []  # list of (left_idx, right_idx) for internal nodes
    queue = [root]
    while queue:
        nd = queue.pop(0)
        if nd.is_leaf:
            nodes.append((1, 0, 0, -1, -1, nd.class_label))
            children.append((-1, -1))
        else:
            nodes.append((0, nd.feature, nd.threshold, -1, -1, 0))
            children.append((len(nodes), len(nodes)+1))  # temporary, will fix after adding children
            queue.append(nd.left)
            queue.append(nd.right)
    # Now fix children indices: we need to know the actual indices of left and right children.
    # Since we appended left then right, and we process queue in FIFO, the indices are correct if we assign sequentially.
    # Actually, the above does not work because the queue grows. Let's do a proper BFS with index assignment.
    # We'll use a list of nodes and a queue of (node, parent_index, is_left).
    # But we don't need parent index. We'll just build the list in BFS order and record children indices.
    # Let's reimplement:
    nodes = []
    queue = [(root, None, None)]  # (node, parent_idx, is_left)
    while queue:
        nd, parent_idx, is_left = queue.pop(0)
        if parent_idx is not None:
            # update parent's child index
            pass
        # This is getting messy. Let's do a simple recursive function that returns the BFS list.
        # We'll compute the tree size first, then allocate array and fill by BFS.
    # Given time, let's use a simpler approach: store trees in a pre-order array with relative offsets.
    # But the infer.c expects BFS with absolute indices. Let's do a proper BFS now.

    # We'll do a BFS that assigns each node an index as we visit it.
    nodes = []
    queue = [root]
    while queue:
        nd = queue.pop(0)
        if nd.is_leaf:
            nodes.append({'is_leaf': 1, 'feature': 0, 'threshold': 0,
                          'left': -1, 'right': -1, 'class_label': nd.class_label})
        else:
            left_idx = len(nodes) + 1
            right_idx = left_idx + 1  # will be corrected after we add left subtree nodes
            nodes.append({'is_leaf': 0, 'feature': nd.feature, 'threshold': nd.threshold,
                          'left': left_idx, 'right': right_idx, 'class_label': 0})
            queue.append(nd.left)
            queue.append(nd.right)
    # The above left/right indices are wrong because the left subtree may have more than one node.
    # We need to know the size of left subtree. Let's compute subtree sizes recursively.
    def subtree_size(node):
        if node.is_leaf:
            return 1
        return 1 + subtree_size(node.left) + subtree_size(node.right)

    # Now we can do a BFS that correctly sets indices using subtree sizes.
    nodes = []
    queue = [root]
    while queue:
        nd = queue.pop(0)
        if nd.is_leaf:
            nodes.append((1, 0, 0, -1, -1, nd.class_label))
        else:
            left_size = subtree_size(nd.left)
            left_idx = len(nodes) + 1
            right_idx = left_idx + left_size
            nodes.append((0, nd.feature, nd.threshold, left_idx, right_idx, 0))
            queue.append(nd.left)
            queue.append(nd.right)
    return nodes

class DecisionTree:
    def __init__(self, max_depth, min_samples_split, n_features, seed):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_features = n_features
        self.seed = seed
        self.root = None
        self.bfs_nodes = None

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        n_samples = X.shape[0]
        self.root = BuildNode(0, np.arange(n_samples))
        build_tree(X, y, self.max_depth, self.min_samples_split,
                   self.n_features, rng, self.root)
        self.bfs_nodes = tree_to_bfs(self.root)

    def predict_one(self, x):
        node = self.root
        while not node.is_leaf:
            if x[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.class_label

    def predict(self, X):
        return np.array([self.predict_one(x) for x in X])

class RandomForest:
    def __init__(self, n_trees, max_depth, min_samples_split, seed):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.seed = seed
        self.trees = []

    def fit(self, X, y):
        n_samples, n_features = X.shape
        n_feat = int(np.sqrt(n_features))
        rng = np.random.default_rng(self.seed)
        for i in range(self.n_trees):
            # bootstrap sample
            idx = rng.integers(0, n_samples, n_samples)
            X_boot = X[idx]
            y_boot = y[idx]
            tree = DecisionTree(self.max_depth, self.min_samples_split,
                                n_feat, self.seed + i)
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)

    def predict(self, X):
        votes = np.zeros((X.shape[0], 10), dtype=np.int32)
        for tree in self.trees:
            preds = tree.predict(X)
            votes[np.arange(X.shape[0]), preds] += 1
        return votes.argmax(axis=1)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    n = len(X)
    tune_size = int(TUNE_FRAC * n)
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    best_acc = -1.0
    best_params = None
    for n_trees in N_TREES_LIST:
        for max_depth in MAX_DEPTH_LIST:
            for min_samples_split in MIN_SAMPLES_SPLIT_LIST:
                rf = RandomForest(n_trees, max_depth, min_samples_split, SEED)
                rf.fit(X_train, y_train)
                preds = rf.predict(X_tune)
                acc = (preds == y_tune).mean()
                if acc > best_acc:
                    best_acc = acc
                    best_params = (n_trees, max_depth, min_samples_split)
    print(f"Best params: {best_params}, tune acc: {best_acc:.4f}", file=sys.stderr)

    # Retrain on full data
    rf = RandomForest(*best_params, SEED)
    rf.fit(X, y)

    # Write weights.bin
    # Header: magic(4), version(4), n_trees(4), n_classes(4), n_features(4)
    magic = 0x52465354  # "RFST"
    version = 1
    n_trees = len(rf.trees)
    n_classes = card["classes"]
    n_features = X.shape[1]
    header = struct.pack("<IIIII", magic, version, n_trees, n_classes, n_features)
    out = bytearray(header)
    for tree in rf.trees:
        nodes = tree.bfs_nodes
        out += struct.pack("<I", len(nodes))
        for nd in nodes:
            is_leaf, feat, thresh, left, right, cls = nd
            out += struct.pack("<BBBBiii", is_leaf, feat, thresh, 0, left, right, cls)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-rf inference: ./infer weights.bin in.rec N */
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

typedef struct {
    int n_nodes;
    Node *nodes;
} Tree;

static uint32_t read_u32(const unsigned char **p) {
    uint32_t v = (*p)[0] | (*p)[1] << 8 | (*p)[2] << 16 | (uint32_t)(*p)[3] << 24;
    *p += 4;
    return v;
}
static int32_t read_i32(const unsigned char **p) {
    int32_t v = (int32_t)read_u32(p);
    return v;
}
static uint8_t read_u8(const unsigned char **p) {
    uint8_t v = **p;
    *p += 1;
    return v;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    const unsigned char *p = wbuf;

    uint32_t magic = read_u32(&p);
    if (magic != 0x52465354) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t version = read_u32(&p);
    if (version != 1) { fprintf(stderr, "bad weights version\n"); return 3; }
    uint32_t n_trees = read_u32(&p);
    uint32_t n_classes = read_u32(&p);
    uint32_t n_features = read_u32(&p);
    if (n_classes < 1 || n_classes > 256 || n_features != 64) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }

    Tree *trees = malloc(n_trees * sizeof(Tree));
    for (uint32_t t = 0; t < n_trees; t++) {
        uint32_t n_nodes = read_u32(&p);
        trees[t].n_nodes = n_nodes;
        trees[t].nodes = malloc(n_nodes * sizeof(Node));
        for (uint32_t i = 0; i < n_nodes; i++) {
            Node *nd = &trees[t].nodes[i];
            nd->is_leaf = read_u8(&p);
            nd->feature = read_u8(&p);
            nd->threshold = read_u8(&p);
            p++; /* pad */
            nd->left = read_i32(&p);
            nd->right = read_i32(&p);
            nd->class_label = read_i32(&p);
        }
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int *votes = calloc(n_classes, sizeof(int));
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != n_features) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, n_features); return 3; }
        memset(votes, 0, n_classes * sizeof(int));
        for (uint32_t t = 0; t < n_trees; t++) {
            Node *nodes = trees[t].nodes;
            int idx = 0;
            while (1) {
                Node *nd = &nodes[idx];
                if (nd->is_leaf) {
                    votes[nd->class_label]++;
                    break;
                }
                uint8_t val = xi[nd->feature];
                if (val <= nd->threshold) idx = nd->left;
                else idx = nd->right;
            }
        }
        int best = 0;
        for (int c = 1; c < (int)n_classes; c++)
            if (votes[c] > votes[best]) best = c;
        out_byte = (unsigned char)best;
        put_rec(stdout, &out_byte, 1);
    }

    for (uint32_t t = 0; t < n_trees; t++) free(trees[t].nodes);
    free(trees);
    free(votes);
    free(wbuf);
    free(x);
    return 0;
}
```