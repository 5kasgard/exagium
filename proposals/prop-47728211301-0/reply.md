```hypothesis
Family: label-rf (random forest). Random forests handle non-linear interactions in pixel data well and are robust to noise. With 20 trees of depth 10, we expect ~0.97 accuracy, beating label-linear (0.9613) at similar CPU cost (tree traversal is fast). If accuracy is below 0.96 or inference cost exceeds label-mlp16, the model does not meet the goal.
```

```python
"""Random forest for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 42), single thread, stdlib + numpy only."""
import json, struct, sys, math

import numpy as np

# Fixed hyperparameters (no tuning split used)
SEED = 42
N_TREES = 20
MAX_DEPTH = 10
MIN_SAMPLES_SPLIT = 2
MIN_SAMPLES_LEAF = 1
MAX_FEATURES = 8  # sqrt(64) ≈ 8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class Node:
    __slots__ = ("feature", "threshold", "left", "right")
    def __init__(self, feature, threshold, left, right):
        self.feature = feature      # -1 for leaf
        self.threshold = threshold  # float32
        self.left = left            # int32 (child index or class)
        self.right = right          # int32 (child index or 0)

def gini_impurity(y, n_classes):
    if len(y) == 0:
        return 0.0
    counts = np.bincount(y, minlength=n_classes)
    probs = counts / len(y)
    return 1.0 - np.sum(probs * probs)

def best_split(X, y, indices, features, n_classes, rng):
    best_gini = float('inf')
    best_feat = -1
    best_thresh = 0.0
    n_samples = len(indices)
    if n_samples < MIN_SAMPLES_SPLIT:
        return -1, 0.0
    # For each candidate feature, try thresholds at midpoints of unique values
    for feat in features:
        vals = X[indices, feat]
        uniq = np.unique(vals)
        if len(uniq) <= 1:
            continue
        thresholds = (uniq[:-1] + uniq[1:]) / 2.0
        for thresh in thresholds:
            left_mask = vals <= thresh
            right_mask = ~left_mask
            if np.sum(left_mask) < MIN_SAMPLES_LEAF or np.sum(right_mask) < MIN_SAMPLES_LEAF:
                continue
            left_y = y[indices[left_mask]]
            right_y = y[indices[right_mask]]
            gini = (len(left_y) * gini_impurity(left_y, n_classes) +
                    len(right_y) * gini_impurity(right_y, n_classes)) / n_samples
            if gini < best_gini:
                best_gini = gini
                best_feat = feat
                best_thresh = thresh
    return best_feat, best_thresh

def build_tree(X, y, indices, depth, n_classes, n_features, rng, nodes):
    # Check stopping criteria
    if depth >= MAX_DEPTH or len(indices) < MIN_SAMPLES_SPLIT:
        leaf_class = int(np.bincount(y[indices], minlength=n_classes).argmax())
        nodes.append(Node(-1, 0.0, leaf_class, 0))
        return len(nodes) - 1
    # Check if pure
    uniq = np.unique(y[indices])
    if len(uniq) == 1:
        leaf_class = int(uniq[0])
        nodes.append(Node(-1, 0.0, leaf_class, 0))
        return len(nodes) - 1
    # Choose random subset of features
    feat_subset = rng.choice(n_features, MAX_FEATURES, replace=False)
    feat, thresh = best_split(X, y, indices, feat_subset, n_classes, rng)
    if feat == -1:
        leaf_class = int(np.bincount(y[indices], minlength=n_classes).argmax())
        nodes.append(Node(-1, 0.0, leaf_class, 0))
        return len(nodes) - 1
    # Split
    vals = X[indices, feat]
    left_mask = vals <= thresh
    right_mask = ~left_mask
    left_indices = indices[left_mask]
    right_indices = indices[right_mask]
    # Create internal node (placeholder, will fill children after recursion)
    node_idx = len(nodes)
    nodes.append(Node(feat, float(thresh), -1, -1))
    left_child = build_tree(X, y, left_indices, depth+1, n_classes, n_features, rng, nodes)
    right_child = build_tree(X, y, right_indices, depth+1, n_classes, n_features, rng, nodes)
    nodes[node_idx].left = left_child
    nodes[node_idx].right = right_child
    return node_idx

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = b"".join(records(sys.argv[2]))
    y_bytes = b"".join(records(sys.argv[3]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, d)
    y = np.frombuffer(y_bytes, dtype=np.uint8)
    n, n_features = X.shape
    assert n_features == d
    assert C <= 256

    rng = np.random.default_rng(SEED)
    all_trees_nodes = []
    tree_node_counts = []

    for t in range(N_TREES):
        # Bootstrap sample
        tree_seed = rng.integers(0, 2**31)
        tree_rng = np.random.default_rng(tree_seed)
        boot_idx = tree_rng.choice(n, n, replace=True)
        nodes = []
        build_tree(X, y, boot_idx, 0, C, n_features, tree_rng, nodes)
        all_trees_nodes.append(nodes)
        tree_node_counts.append(len(nodes))

    # Serialize weights.bin
    # Magic: 0x52465354 ('RFST')
    # Header: n_trees (i32), n_classes (i32), n_features (i32)
    # Per tree: n_nodes (i32), then n_nodes * Node (each: i32 feature, f32 threshold, i32 left, i32 right)
    magic = 0x52465354
    header = struct.pack("<4i", magic, N_TREES, C, n_features)
    out = bytearray(header)
    for nodes in all_trees_nodes:
        out += struct.pack("<i", len(nodes))
        for nd in nodes:
            out += struct.pack("<ifii", nd.feature, nd.threshold, nd.left, nd.right)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Random forest inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the majority vote class.
 * Weights format: magic 0x52465354, n_trees, n_classes, n_features;
 * per tree: n_nodes, then n_nodes * (int32 feature, float threshold, int32 left, int32 right).
 * Leaf: feature = -1, left = class index. */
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

typedef struct { int32_t feature; float threshold; int32_t left; int32_t right; } Node;
typedef struct { int32_t n_nodes; Node *nodes; } Tree;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x52465354) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t n_trees = (int32_t)hdr[1];
    int32_t n_classes = (int32_t)hdr[2];
    int32_t n_features = (int32_t)hdr[3];
    if (n_trees <= 0 || n_classes <= 0 || n_classes > 256 || n_features != 64) {
        fprintf(stderr, "bad header values\n"); return 3; }
    size_t offset = 16;
    Tree *trees = malloc(n_trees * sizeof(Tree));
    for (int t = 0; t < n_trees; t++) {
        if (offset + 4 > (size_t)nw) { fprintf(stderr, "truncated tree count\n"); return 3; }
        int32_t n_nodes = *(int32_t *)(wb + offset); offset += 4;
        if (n_nodes <= 0) { fprintf(stderr, "bad node count\n"); return 3; }
        if (offset + (size_t)n_nodes * 16 > (size_t)nw) { fprintf(stderr, "truncated nodes\n"); return 3; }
        trees[t].n_nodes = n_nodes;
        trees[t].nodes = (Node *)(wb + offset);
        offset += (size_t)n_nodes * 16;
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int *votes = malloc(n_classes * sizeof(int));
    unsigned char out_byte;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != n_features) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, n_features); return 3; }
        memset(votes, 0, n_classes * sizeof(int));
        for (int t = 0; t < n_trees; t++) {
            int node_idx = 0;
            while (1) {
                Node nd = trees[t].nodes[node_idx];
                if (nd.feature == -1) { votes[nd.left]++; break; }
                float val = (float)xi[nd.feature];
                node_idx = (val <= nd.threshold) ? nd.left : nd.right;
            }
        }
        int best = 0;
        for (int c = 1; c < n_classes; c++) if (votes[c] > votes[best]) best = c;
        out_byte = (unsigned char)best;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```