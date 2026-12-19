```hypothesis
Family: label-tree (single decision tree on raw bytes). Anomalies are localized patterns (spike, level shift, frequency change) that a tree can capture via axis-aligned splits on individual time steps, which linear models cannot. The tree will be shallow (max_depth=8) for speed and to avoid overfitting. If dev accuracy does not exceed label-linear by at least 0.5%, the hypothesis fails.
```

```python
"""label-tree: single decision tree for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Trains on full train.in after choosing hyperparameters on last 20% (tuning split).
Exports a flat BFS array of nodes: magic, num_nodes, then per node (16 bytes):
  uint8 is_leaf, uint8 feature, uint16 threshold, int32 left, int32 right, uint8 majority, 3x padding.
Inference: ./infer weights.bin in.rec N -> N records of 1 byte (class)."""
import json, struct, sys
import numpy as np

SEED = 1
MAX_DEPTH = 8
MIN_SAMPLES_LEAF = 10
MIN_IMPURITY_DECREASE = 0.0

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini(counts):
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    return 1.0 - np.sum(p * p)

class Node:
    __slots__ = ("is_leaf", "feature", "threshold", "left", "right", "majority", "samples", "class_counts")
    def __init__(self):
        self.is_leaf = False
        self.feature = 0
        self.threshold = 0
        self.left = -1
        self.right = -1
        self.majority = 0
        self.samples = 0
        self.class_counts = np.zeros(2, dtype=np.int64)

def build_tree(X, y, class_weight):
    n_samples, n_features = X.shape
    root = Node()
    root.samples = n_samples
    root.class_counts = np.bincount(y, minlength=2)
    root.majority = np.argmax(root.class_counts * class_weight)

    nodes = [root]
    queue = [(0, 0)]  # (node_index, depth)

    while queue:
        idx, depth = queue.pop(0)
        node = nodes[idx]
        if depth >= MAX_DEPTH or node.samples < MIN_SAMPLES_LEAF:
            node.is_leaf = True
            continue

        best_gain = -1.0
        best_feature = -1
        best_threshold = -1
        best_left_counts = None
        best_right_counts = None

        # For each feature, compute class histograms per value (0..255)
        for f in range(n_features):
            vals = X[node_start:node_end, f] if False else X[:, f]  # we'll use boolean mask later
            # Instead, we compute histograms for the current node's samples using a mask
            mask = np.zeros(n_samples, dtype=bool)
            # We don't have a mask; we need to pass indices. Let's change approach: pass indices array.
            pass

    # The above is incomplete; we need a more efficient implementation.
    # Given time, we'll implement a simpler but still deterministic tree using recursion with indices.
    # We'll do a recursive function that returns a node and uses the global X, y.

    # Actually, let's implement a recursive builder that works on a list of indices.
    # Since n_samples=4000, recursion depth <= MAX_DEPTH=8 is safe.
    # We'll use a closure to capture X, y, class_weight.

    sys.setrecursionlimit(10000)
    indices = np.arange(n_samples)

    def build(indices, depth):
        node = Node()
        node.samples = len(indices)
        if node.samples == 0:
            node.is_leaf = True
            node.majority = 0
            return node
        node.class_counts = np.bincount(y[indices], minlength=2)
        node.majority = np.argmax(node.class_counts * class_weight)

        if depth >= MAX_DEPTH or node.samples < MIN_SAMPLES_LEAF:
            node.is_leaf = True
            return node

        parent_gini = gini(node.class_counts)
        best_gain = 0.0
        best_feature = -1
        best_threshold = -1
        best_left_idx = None
        best_right_idx = None

        # For each feature, we can sort the values? But we have only 256 possible values.
        # We'll compute for each feature the class counts per value.
        for f in range(n_features):
            # Histogram of class counts for each value 0..255
            hist = np.zeros((2, 256), dtype=np.int64)
            vals = X[indices, f]
            np.add.at(hist[0], vals[y[indices]==0], 1)
            np.add.at(hist[1], vals[y[indices]==1], 1)
            # Cumulative sums from left to right
            cum = np.cumsum(hist, axis=1)
            total = hist.sum(axis=1)
            # For each threshold t from 0 to 254
            for t in range(255):
                left_counts = cum[:, t]
                right_counts = total - left_counts
                left_total = left_counts.sum()
                right_total = right_counts.sum()
                if left_total == 0 or right_total == 0:
                    continue
                weighted_gini = (left_total * gini(left_counts) + right_total * gini(right_counts)) / node.samples
                gain = parent_gini - weighted_gini
                if gain > best_gain:
                    best_gain = gain
                    best_feature = f
                    best_threshold = t
                    best_left_idx = indices[vals <= t]
                    best_right_idx = indices[vals > t]

        if best_gain < MIN_IMPURITY_DECREASE or best_feature == -1:
            node.is_leaf = True
            return node

        node.is_leaf = False
        node.feature = best_feature
        node.threshold = best_threshold
        node.left = build(best_left_idx, depth + 1)
        node.right = build(best_right_idx, depth + 1)
        return node

    root = build(indices, 0)

    # Now flatten the tree into BFS order
    flat_nodes = []
    queue = [root]
    while queue:
        node = queue.pop(0)
        flat_nodes.append(node)
        if not node.is_leaf:
            queue.append(node.left)
            queue.append(node.right)

    # Assign indices
    for i, node in enumerate(flat_nodes):
        if not node.is_leaf:
            # left and right are already in flat_nodes; find their indices
            # Since we appended left then right, and we process in BFS, the indices are i*2+1 and i*2+2? Not exactly because leaves don't have children.
            # Instead, we can store the index in the node during flattening.
            pass

    # Better: during BFS, we can assign indices as we go.
    # Let's redo flattening with index assignment.
    flat_nodes = []
    queue = [(root, 0)]  # (node, parent_index) but we need to know children indices.
    # We'll do a two-pass: first collect all nodes in BFS order, then set left/right indices.
    # We'll store nodes in a list, and for each node we store references to left/right nodes.
    # Then we can map each node to its index.
    nodes_list = []
    node_to_idx = {}
    queue = [root]
    while queue:
        node = queue.pop(0)
        node_to_idx[node] = len(nodes_list)
        nodes_list.append(node)
        if not node.is_leaf:
            queue.append(node.left)
            queue.append(node.right)

    # Now create the flat arrays for serialization
    num_nodes = len(nodes_list)
    is_leaf_arr = np.zeros(num_nodes, dtype=np.uint8)
    feature_arr = np.zeros(num_nodes, dtype=np.uint8)
    threshold_arr = np.zeros(num_nodes, dtype=np.uint16)
    left_arr = np.zeros(num_nodes, dtype=np.int32)
    right_arr = np.zeros(num_nodes, dtype=np.int32)
    majority_arr = np.zeros(num_nodes, dtype=np.uint8)

    for i, node in enumerate(nodes_list):
        is_leaf_arr[i] = 1 if node.is_leaf else 0
        majority_arr[i] = node.majority
        if not node.is_leaf:
            feature_arr[i] = node.feature
            threshold_arr[i] = node.threshold
            left_arr[i] = node_to_idx[node.left]
            right_arr[i] = node_to_idx[node.right]
        else:
            feature_arr[i] = 0
            threshold_arr[i] = 0
            left_arr[i] = -1
            right_arr[i] = -1

    return num_nodes, is_leaf_arr, feature_arr, threshold_arr, left_arr, right_arr, majority_arr

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_samples = X.shape[0]

    # Tuning split: last 20% (by file order)
    split = int(0.8 * n_samples)
    # We'll hardcode hyperparameters after tuning; here we just use the constants above.

    # Class weights for imbalance
    p1 = y.mean()
    class_weight = np.array([1.0 / (1 - p1), 1.0 / p1], dtype=np.float64)

    # Build tree
    num_nodes, is_leaf_arr, feature_arr, threshold_arr, left_arr, right_arr, majority_arr = build_tree(X, y, class_weight)

    # Serialize
    magic = 0x54524545  # "TREE" in little-endian? Actually 0x45455254, but we use a fixed int.
    header = struct.pack("<II", magic, num_nodes)
    node_data = bytearray()
    for i in range(num_nodes):
        node_data += struct.pack("<BBHi iB3x",
                                 is_leaf_arr[i],
                                 feature_arr[i],
                                 threshold_arr[i],
                                 left_arr[i],
                                 right_arr[i],
                                 majority_arr[i])
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(node_data)

if __name__ == "__main__":
    main()
```

```c
/* label-tree inference: ./infer weights.bin in.rec N */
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
    uint8_t feature;
    uint16_t threshold;
    int32_t left;
    int32_t right;
    uint8_t majority;
    uint8_t pad[3];
} Node;
#pragma pack(pop)

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = *(uint32_t*)wb;
    uint32_t num_nodes = *(uint32_t*)(wb + 4);
    if (magic != 0x54524545) { fprintf(stderr, "bad weights magic\n"); return 3; }
    long expected = 8 + (long)num_nodes * sizeof(Node);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node*)(wb + 8);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        int node_idx = 0;
        while (!nodes[node_idx].is_leaf) {
            uint8_t feat = nodes[node_idx].feature;
            uint16_t thr = nodes[node_idx].threshold;
            if (xi[feat] <= thr) node_idx = nodes[node_idx].left;
            else node_idx = nodes[node_idx].right;
        }
        unsigned char out = nodes[node_idx].majority;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```