```hypothesis
The "label-tree" family trains a single deterministic CART decision tree on the 64 ordinal pixel features (0–16).  
Greedy splitting with histogram-based Gini impurity is fast to train and yields a tiny tree.  
Inference is a handful of branch instructions per item, so it should match or beat label-linear’s 0.9613 accuracy  
while using far fewer instructions per item. If dev accuracy stays below 0.96 or Ir/item exceeds label-linear, the hypothesis fails.
```

```python
"""label-tree: single CART decision tree for ordinal byte features.
train.py card.json train.in train.key weights.bin
Deterministic (fixed seed), single thread, stdlib + numpy only."""
import json, struct, sys
import numpy as np

SEED = 1
MIN_SAMPLES_LEAF = 1
MAX_DEPTH_CANDIDATES = [5, 8, 10, 12, 15, 18, 20, 25, 30]

def read_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_histograms(X, y, n_classes):
    """X: (n, d) uint8, y: (n,) int. Returns hist[d][17][n_classes]"""
    n, d = X.shape
    hist = np.zeros((d, 17, n_classes), dtype=np.int32)
    for j in range(d):
        # values are 0..16
        np.add.at(hist[j], (X[:, j], y), 1)
    return hist

def gini_impurity(counts):
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    return 1.0 - np.sum(p * p)

def find_best_split(hist, n_classes, min_samples_leaf):
    """hist: (d, 17, n_classes). Returns (best_feature, best_threshold, best_gini) or None."""
    d = hist.shape[0]
    total_counts = hist.sum(axis=1)  # (d, n_classes)
    total_samples = total_counts.sum(axis=1)  # (d,)
    best_gini = float('inf')
    best_feat = -1
    best_thresh = -1
    for feat in range(d):
        # cumulative sums over values 0..16
        cum_counts = np.cumsum(hist[feat], axis=0)  # (17, n_classes)
        cum_samples = np.cumsum(hist[feat].sum(axis=1))  # (17,)
        # thresholds 0..15 (split <= t vs > t)
        for t in range(16):
            left_counts = cum_counts[t]
            right_counts = total_counts[feat] - left_counts
            left_n = cum_samples[t]
            right_n = total_samples[feat] - left_n
            if left_n < min_samples_leaf or right_n < min_samples_leaf:
                continue
            gini_left = gini_impurity(left_counts)
            gini_right = gini_impurity(right_counts)
            weighted_gini = (left_n * gini_left + right_n * gini_right) / (left_n + right_n)
            if weighted_gini < best_gini:
                best_gini = weighted_gini
                best_feat = feat
                best_thresh = t
    if best_feat == -1:
        return None
    return best_feat, best_thresh, best_gini

def majority_class(y):
    return np.bincount(y).argmax()

class TreeBuilder:
    def __init__(self, n_classes, max_depth, min_samples_leaf):
        self.n_classes = n_classes
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.is_leaf = []
        self.leaf_class = []
        self.split_feat = []
        self.split_thresh = []
        self.left_child = []
        self.right_child = []

    def build(self, X, y, depth=0):
        node_idx = len(self.is_leaf)
        # stopping criteria
        if depth >= self.max_depth or len(np.unique(y)) == 1 or len(y) < 2 * self.min_samples_leaf:
            self.is_leaf.append(1)
            self.leaf_class.append(int(majority_class(y)))
            self.split_feat.append(0)
            self.split_thresh.append(0)
            self.left_child.append(-1)
            self.right_child.append(-1)
            return node_idx

        hist = build_histograms(X, y, self.n_classes)
        split = find_best_split(hist, self.n_classes, self.min_samples_leaf)
        if split is None:
            self.is_leaf.append(1)
            self.leaf_class.append(int(majority_class(y)))
            self.split_feat.append(0)
            self.split_thresh.append(0)
            self.left_child.append(-1)
            self.right_child.append(-1)
            return node_idx

        feat, thresh, _ = split
        mask = X[:, feat] <= thresh
        if mask.sum() == 0 or (~mask).sum() == 0:
            self.is_leaf.append(1)
            self.leaf_class.append(int(majority_class(y)))
            self.split_feat.append(0)
            self.split_thresh.append(0)
            self.left_child.append(-1)
            self.right_child.append(-1)
            return node_idx

        self.is_leaf.append(0)
        self.leaf_class.append(0)
        self.split_feat.append(feat)
        self.split_thresh.append(thresh)
        # placeholder children
        self.left_child.append(-1)
        self.right_child.append(-1)
        left_idx = self.build(X[mask], y[mask], depth + 1)
        right_idx = self.build(X[~mask], y[~mask], depth + 1)
        self.left_child[node_idx] = left_idx
        self.right_child[node_idx] = right_idx
        return node_idx

def evaluate_tree(builder, X, y):
    n = X.shape[0]
    correct = 0
    for i in range(n):
        node = 0
        while builder.is_leaf[node] == 0:
            feat = builder.split_feat[node]
            thresh = builder.split_thresh[node]
            if X[i, feat] <= thresh:
                node = builder.left_child[node]
            else:
                node = builder.right_child[node]
        if builder.leaf_class[node] == y[i]:
            correct += 1
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = b"".join(read_records(sys.argv[2]))
    y_bytes = b"".join(read_records(sys.argv[3]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, d)
    y = np.frombuffer(y_bytes, dtype=np.uint8)
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    best_depth = MAX_DEPTH_CANDIDATES[0]
    best_acc = -1.0
    for depth in MAX_DEPTH_CANDIDATES:
        builder = TreeBuilder(C, depth, MIN_SAMPLES_LEAF)
        builder.build(X_train, y_train)
        acc = evaluate_tree(builder, X_val, y_val)
        if acc > best_acc:
            best_acc = acc
            best_depth = depth

    # final tree on all data
    final_builder = TreeBuilder(C, best_depth, MIN_SAMPLES_LEAF)
    final_builder.build(X, y)

    # write weights.bin
    # magic: 0x54524545 ("TREE" in little-endian? Actually 'EERT' but unique)
    magic = 0x54524545
    num_nodes = len(final_builder.is_leaf)
    # each node: 16 bytes
    #   uint8 is_leaf, uint8 feat, uint8 thresh, uint8 pad
    #   int32 left, int32 right
    #   uint8 class, uint8 pad[3]
    out = bytearray()
    out += struct.pack("<I", magic)
    out += struct.pack("<I", num_nodes)
    for i in range(num_nodes):
        out += struct.pack("<BBBB",
                           final_builder.is_leaf[i],
                           final_builder.split_feat[i],
                           final_builder.split_thresh[i],
                           0)
        out += struct.pack("<ii",
                           final_builder.left_child[i],
                           final_builder.right_child[i])
        out += struct.pack("<BBBB",
                           final_builder.leaf_class[i],
                           0, 0, 0)
    open(sys.argv[4], "wb").write(out)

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

typedef struct {
    uint8_t is_leaf;
    uint8_t feat;
    uint8_t thresh;
    uint8_t pad0;
    int32_t left;
    int32_t right;
    uint8_t klass;
    uint8_t pad1[3];
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = *(uint32_t*)wb;
    if (magic != 0x54524545) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t num_nodes = *(uint32_t*)(wb + 4);
    if (nw != 8 + (long)num_nodes * 16) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node*)(wb + 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        int node = 0;
        while (nodes[node].is_leaf == 0) {
            uint8_t feat = nodes[node].feat;
            uint8_t thresh = nodes[node].thresh;
            if (xi[feat] <= thresh) node = nodes[node].left;
            else node = nodes[node].right;
        }
        unsigned char out = nodes[node].klass;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```