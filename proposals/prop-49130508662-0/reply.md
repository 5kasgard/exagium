```hypothesis
Propose label-rf: a small random forest (30 trees, max depth 10, sqrt(64)=8 features per split) trained on the full optdigits set. Random forests excel on tabular pixel data, typically beating linear models and small MLPs, with inference cost dominated by simple tree traversals. If dev accuracy ≤ 0.9613 (label-linear) or instructions/item ≥ 8685 (label-mlp16), the family does not justify its existence.
```

```python
"""label-rf: Random forest for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, numpy only.
Weights format: magic 0x52465354, n_trees, n_features, n_classes,
then per tree: n_nodes, then nodes (int16 feat, uint8 thresh, int32 left, int32 right, int8 leaf_class)."""
import json, struct, sys
import numpy as np

SEED = 1
N_TREES = 30
MAX_DEPTH = 10
MIN_SAMPLES_LEAF = 5
MAX_FEATURES = 8  # sqrt(64)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class Node:
    __slots__ = ("feat", "thresh", "left", "right", "leaf_class")
    def __init__(self, feat=-1, thresh=0, left=-1, right=-1, leaf_class=-1):
        self.feat = feat
        self.thresh = thresh
        self.left = left
        self.right = right
        self.leaf_class = leaf_class

def gini(y):
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, feat_indices, rng):
    best_gini = 1.0
    best_feat = -1
    best_thresh = 0
    n_samples = len(y)
    if n_samples < 2 * MIN_SAMPLES_LEAF:
        return -1, 0
    for f in feat_indices:
        vals = X[:, f]
        unique = np.unique(vals)
        if len(unique) <= 1:
            continue
        thresholds = (unique[:-1] + unique[1:]) / 2.0
        for t in thresholds:
            left_mask = vals <= t
            right_mask = ~left_mask
            if left_mask.sum() < MIN_SAMPLES_LEAF or right_mask.sum() < MIN_SAMPLES_LEAF:
                continue
            g = (left_mask.sum() * gini(y[left_mask]) + right_mask.sum() * gini(y[right_mask])) / n_samples
            if g < best_gini:
                best_gini = g
                best_feat = f
                best_thresh = t
    return best_feat, best_thresh

def build_tree(X, y, depth, rng, n_features):
    node = Node()
    if depth >= MAX_DEPTH or len(y) < 2 * MIN_SAMPLES_LEAF or gini(y) == 0:
        node.leaf_class = int(np.bincount(y).argmax())
        return node
    feat_indices = rng.choice(n_features, MAX_FEATURES, replace=False)
    feat, thresh = best_split(X, y, feat_indices, rng)
    if feat == -1:
        node.leaf_class = int(np.bincount(y).argmax())
        return node
    left_mask = X[:, feat] <= thresh
    right_mask = ~left_mask
    node.feat = feat
    node.thresh = int(thresh)  # threshold is integer (0..15)
    node.left = build_tree(X[left_mask], y[left_mask], depth + 1, rng, n_features)
    node.right = build_tree(X[right_mask], y[right_mask], depth + 1, rng, n_features)
    return node

def tree_to_arrays(node, nodes_list):
    idx = len(nodes_list)
    nodes_list.append(node)
    if node.feat != -1:
        node.left = tree_to_arrays(node.left, nodes_list)
        node.right = tree_to_arrays(node.right, nodes_list)
    return idx

def serialize_tree(nodes):
    # each node: int16 feat, uint8 thresh, int32 left, int32 right, int8 leaf_class
    out = bytearray()
    for n in nodes:
        out += struct.pack("<h b i i b", n.feat, n.thresh, n.left, n.right, n.leaf_class)
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_features = X.shape[1]
    n_classes = card["classes"]
    rng = np.random.default_rng(SEED)

    all_trees_bytes = bytearray()
    tree_offsets = []
    for t in range(N_TREES):
        # bootstrap sample
        idx = rng.integers(0, len(y), len(y))
        Xb, yb = X[idx], y[idx]
        root = build_tree(Xb, yb, 0, rng, n_features)
        nodes = []
        tree_to_arrays(root, nodes)
        tree_bytes = serialize_tree(nodes)
        tree_offsets.append(len(all_trees_bytes))
        all_trees_bytes += struct.pack("<i", len(nodes)) + tree_bytes

    header = struct.pack("<iiii", 0x52465354, N_TREES, n_features, n_classes)
    offsets_bytes = struct.pack("<" + "i" * N_TREES, *tree_offsets)
    out = header + offsets_bytes + all_trees_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-rf inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: one byte class per record (4-byte LE length + byte). */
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
    int16_t feat;
    uint8_t thresh;
    int32_t left;
    int32_t right;
    int8_t leaf_class;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x52465354) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_trees = hdr[1], n_features = hdr[2], n_classes = hdr[3];
    if (n_trees <= 0 || n_features != 64 || n_classes != 10) { fprintf(stderr, "bad header\n"); return 3; }
    uint32_t *offsets = (uint32_t *)(wb + 16);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        int votes[10] = {0};
        for (int t = 0; t < n_trees; t++) {
            Node *nodes = (Node *)(wb + offsets[t] + 4); // skip n_nodes
            int32_t node_idx = 0;
            while (1) {
                Node n = nodes[node_idx];
                if (n.feat == -1) { votes[n.leaf_class]++; break; }
                if (xi[n.feat] <= n.thresh) node_idx = n.left;
                else node_idx = n.right;
            }
        }
        int best = 0;
        for (int c = 1; c < 10; c++) if (votes[c] > votes[best]) best = c;
        put_rec(stdout, (unsigned char *)&best, 1);
    }
    return 0;
}
```