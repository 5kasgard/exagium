```hypothesis
We propose a Random Forest family (label-forest) with a small number of shallow trees.
Since optdigits features are low-dimensional ordinal pixel counts (0–16), axis-aligned splits
can capture local patterns effectively. A forest of 20 trees of depth 10 provides non-linear
decision boundaries while remaining extremely fast at inference (only integer comparisons).
We expect it to surpass label-linear's 0.9613 accuracy with comparable or lower instruction
count. If dev accuracy is ≤0.9613 or instructions per item exceed label-linear's 5058,
the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 12345
MIN_SAMPLES_LEAF = 5
N_TREES_OPTIONS = [10, 20, 30]
MAX_DEPTH_OPTIONS = [8, 10, 12]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_tree(X, y, indices, max_depth, rng):
    """Build a single decision tree, return list of nodes in BFS order.
    Each node is a tuple: (is_leaf, feature, threshold, left, right)
    For leaf: is_leaf=1, feature=0, threshold=0, left=class, right=0.
    For internal: is_leaf=0, feature in 0..63, threshold in 0..15, left/right = child indices.
    """
    n_features = X.shape[1]
    n_sub = max(1, int(math.sqrt(n_features)))
    nodes = []  # each node will be a dict during construction
    # queue holds (node_index, sample_indices, depth)
    queue = [(0, indices, 0)]
    nodes.append(None)  # placeholder for root

    while queue:
        node_idx, idxs, depth = queue.pop(0)
        # Check stopping criteria
        if depth >= max_depth or len(idxs) < MIN_SAMPLES_LEAF:
            cls = np.bincount(y[idxs]).argmax()
            nodes[node_idx] = (1, 0, 0, int(cls), 0)
            continue
        # Check if pure
        if np.all(y[idxs] == y[idxs[0]]):
            nodes[node_idx] = (1, 0, 0, int(y[idxs[0]]), 0)
            continue

        # Random feature subset
        feats = rng.choice(n_features, n_sub, replace=False)
        best_gini = 1.0
        best_f = -1
        best_t = -1
        best_left = None
        best_right = None

        for f in feats:
            vals = X[idxs, f]
            # For each possible threshold (0..15), split <=t vs >t
            # Compute class counts for left and right efficiently
            # Since values are 0..16, we can accumulate counts per value
            # We'll just loop over thresholds; n=len(idxs) is small.
            for t in range(16):
                left_mask = vals <= t
                right_mask = vals > t
                nl = left_mask.sum()
                nr = right_mask.sum()
                if nl == 0 or nr == 0:
                    continue
                # Gini impurity
                left_classes = y[idxs[left_mask]]
                right_classes = y[idxs[right_mask]]
                # Compute gini for left
                _, left_counts = np.unique(left_classes, return_counts=True)
                left_gini = 1.0 - np.sum((left_counts / nl) ** 2)
                # Right
                _, right_counts = np.unique(right_classes, return_counts=True)
                right_gini = 1.0 - np.sum((right_counts / nr) ** 2)
                gini = (nl * left_gini + nr * right_gini) / (nl + nr)
                if gini < best_gini:
                    best_gini = gini
                    best_f = f
                    best_t = t
                    best_left = idxs[left_mask]
                    best_right = idxs[right_mask]

        if best_f == -1:  # no good split
            cls = np.bincount(y[idxs]).argmax()
            nodes[node_idx] = (1, 0, 0, int(cls), 0)
            continue

        # Create children
        left_idx = len(nodes)
        right_idx = left_idx + 1
        nodes.append(None)
        nodes.append(None)
        queue.append((left_idx, best_left, depth + 1))
        queue.append((right_idx, best_right, depth + 1))
        nodes[node_idx] = (0, int(best_f), int(best_t), left_idx, right_idx)

    # Convert to flat tuples (already done)
    return nodes


def predict_tree(nodes, x):
    """Traverse a single tree (list of nodes) for one sample x (uint8 array)."""
    idx = 0
    while True:
        is_leaf, feat, thresh, left, right = nodes[idx]
        if is_leaf:
            return left
        if x[feat] <= thresh:
            idx = left
        else:
            idx = right


def evaluate_forest(trees, X, y):
    n = X.shape[0]
    correct = 0
    for i in range(n):
        votes = np.zeros(10, dtype=np.int32)
        for tree in trees:
            cls = predict_tree(tree, X[i])
            votes[cls] += 1
        pred = votes.argmax()
        if pred == y[i]:
            correct += 1
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Tuning split: last 20% in file order
    n_tune = int(0.2 * n)
    train_idx = np.arange(n - n_tune)
    tune_idx = np.arange(n - n_tune, n)

    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_forest = None

    for n_trees in N_TREES_OPTIONS:
        for max_depth in MAX_DEPTH_OPTIONS:
            forest = []
            for t in range(n_trees):
                # Bootstrap sample
                boot_idx = rng.choice(len(X_train), len(X_train), replace=True)
                tree = build_tree(X_train, y_train, boot_idx, max_depth, rng)
                forest.append(tree)
            acc = evaluate_forest(forest, X_tune, y_tune)
            if acc > best_acc:
                best_acc = acc
                best_params = (n_trees, max_depth)
                best_forest = forest

    print(f"Best params: n_trees={best_params[0]}, max_depth={best_params[1]}, tune_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best params
    rng = np.random.default_rng(SEED)
    final_forest = []
    for t in range(best_params[0]):
        boot_idx = rng.choice(n, n, replace=True)
        tree = build_tree(X, y, boot_idx, best_params[1], rng)
        final_forest.append(tree)

    # Write weights.bin
    # Format:
    #   magic: 0x464F5245 ('FORE')
    #   version: 1 (int32)
    #   n_trees: int32
    #   n_classes: int32 (10)
    #   n_features: int32 (64)
    # For each tree:
    #   n_nodes: int32
    #   nodes: array of Node (16 bytes each)
    # Node (packed as): uint8 is_leaf, uint8 feature, uint8 threshold, uint8 pad, int32 left, int32 right
    magic = 0x464F5245
    version = 1
    n_trees = best_params[0]
    n_classes = 10
    n_features = 64

    out = bytearray()
    out += struct.pack("<IIIII", magic, version, n_trees, n_classes, n_features)

    for tree in final_forest:
        n_nodes = len(tree)
        out += struct.pack("<I", n_nodes)
        for node in tree:
            is_leaf, feat, thresh, left, right = node
            out += struct.pack("<BBBBii", is_leaf, feat, thresh, 0, left, right)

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
} Node;

static int predict_tree(const Node *nodes, const unsigned char *x) {
    int idx = 0;
    while (1) {
        Node nd = nodes[idx];
        if (nd.is_leaf) return nd.left;
        if (x[nd.feature] <= nd.threshold) idx = nd.left;
        else idx = nd.right;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 20 || hd[0] != 0x464F5245) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int version = hd[1];
    int n_trees = hd[2];
    int n_classes = hd[3];
    int n_features = hd[4];
    if (version != 1 || n_classes != 10 || n_features != 64) { fprintf(stderr, "bad weights header\n"); return 3; }

    const unsigned char *ptr = wb + 20;
    Node **trees = malloc(n_trees * sizeof(Node *));
    int *tree_nnodes = malloc(n_trees * sizeof(int));

    for (int t = 0; t < n_trees; t++) {
        if (ptr + 4 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        int nn = *(const int32_t *)ptr; ptr += 4;
        tree_nnodes[t] = nn;
        if (ptr + (long)nn * 16 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        trees[t] = (Node *)ptr;
        ptr += (long)nn * 16;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best_class;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        int votes[10] = {0};
        for (int t = 0; t < n_trees; t++) {
            int cls = predict_tree(trees[t], xi);
            if (cls >= 0 && cls < 10) votes[cls]++;
        }
        best_class = 0;
        for (int c = 1; c < 10; c++) if (votes[c] > votes[best_class]) best_class = c;
        put_rec(stdout, &best_class, 1);
    }

    free(wb);
    if (x) free(x);
    free(trees);
    free(tree_nnodes);
    return 0;
}
```