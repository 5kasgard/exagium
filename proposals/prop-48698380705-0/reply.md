```hypothesis
Family: label-tinyrf (tiny random forest, 15 trees, depth 4, sqrt(64)=8 features/split).
Why: Random forests capture pixel interactions (strokes, loops) that linear models miss; 15 shallow trees need ~60 comparisons/item vs linear's 640 float adds, so should be faster and more accurate.
Failure: Dev accuracy ≤ 0.9613 (label-linear) or Ir/item ≥ 5058.
```
```python
"""label-tinyrf: Tiny Random Forest for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. 15 trees, max depth 4, sqrt(64)=8 features per split.
Exported as flat node arrays per tree: int32 magic 0x54494E59, version, n_trees, max_depth, n_classes, n_features;
per tree: int32 n_nodes, then n_nodes x (uint8 feature, uint8 threshold, int32 left, int32 right, uint8 leaf_class).
Leaf nodes have feature=255, left=right=-1, leaf_class=0..9."""
import json, struct, sys
import numpy as np

SEED = 1
N_TREES = 15
MAX_DEPTH = 4
MIN_SAMPLES_SPLIT = 2
MIN_SAMPLES_LEAF = 1

MAGIC = 0x54494E59  # "TINY"
VERSION = 1

class Node:
    __slots__ = ('feature', 'threshold', 'left', 'right', 'leaf_class')
    def __init__(self, feature=None, threshold=None, left=None, right=None, leaf_class=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.leaf_class = leaf_class
    def is_leaf(self):
        return self.leaf_class is not None
    def flatten(self):
        nodes = []
        def _flatten(node):
            idx = len(nodes)
            if node.is_leaf():
                nodes.append((255, 255, -1, -1, node.leaf_class))
            else:
                nodes.append((node.feature, node.threshold, -1, -1, 255))
                left_idx = _flatten(node.left)
                right_idx = _flatten(node.right)
                nodes[idx] = (node.feature, node.threshold, left_idx, right_idx, 255)
            return idx
        _flatten(self)
        return nodes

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

def weighted_gini(y_left, y_right):
    n_left, n_right = len(y_left), len(y_right)
    n_total = n_left + n_right
    return (n_left * gini(y_left) + n_right * gini(y_right)) / n_total

def build_tree(X, y, depth, rng, max_depth, min_samples_split, min_samples_leaf, n_features, n_classes):
    if depth >= max_depth or len(y) < min_samples_split or len(np.unique(y)) == 1:
        return Node(leaf_class=int(np.bincount(y, minlength=n_classes).argmax()))
    
    n_sub = max(1, int(np.sqrt(n_features)))
    feat_indices = rng.choice(n_features, n_sub, replace=False)
    
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    
    for f in feat_indices:
        values = X[:, f]
        for t in range(16):
            left_mask = values <= t
            right_mask = ~left_mask
            n_left, n_right = left_mask.sum(), right_mask.sum()
            if n_left < min_samples_leaf or n_right < min_samples_leaf:
                continue
            g = weighted_gini(y[left_mask], y[right_mask])
            if g < best_gini:
                best_gini = g
                best_feat = f
                best_thresh = t
    
    if best_feat == -1:
        return Node(leaf_class=int(np.bincount(y, minlength=n_classes).argmax()))
    
    left_mask = X[:, best_feat] <= best_thresh
    right_mask = ~left_mask
    
    left = build_tree(X[left_mask], y[left_mask], depth + 1, rng, max_depth, min_samples_split, min_samples_leaf, n_features, n_classes)
    right = build_tree(X[right_mask], y[right_mask], depth + 1, rng, max_depth, min_samples_split, min_samples_leaf, n_features, n_classes)
    
    return Node(feature=best_feat, threshold=best_thresh, left=left, right=right)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    n_classes = card["classes"]
    
    rng = np.random.default_rng(SEED)
    all_trees_nodes = []
    
    for tree_idx in range(N_TREES):
        boot_idx = rng.integers(0, n, n)
        X_boot = X[boot_idx]
        y_boot = y[boot_idx]
        
        tree = build_tree(X_boot, y_boot, 0, rng, MAX_DEPTH, MIN_SAMPLES_SPLIT, MIN_SAMPLES_LEAF, d, n_classes)
        nodes = tree.flatten()
        all_trees_nodes.append(nodes)
    
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<6i", MAGIC, VERSION, N_TREES, MAX_DEPTH, n_classes, d))
        for nodes in all_trees_nodes:
            f.write(struct.pack("<i", len(nodes)))
            for feat, thresh, left, right, leaf_class in nodes:
                f.write(struct.pack("<BBiiB", feat, thresh, left, right, leaf_class))

if __name__ == "__main__":
    main()
```
```c
/* label-tinyrf: Tiny Random Forest for label tasks. ./infer weights.bin in.rec N */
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
    uint8_t feature;
    uint8_t threshold;
    int32_t left;
    int32_t right;
    uint8_t leaf_class;
} Node;

typedef struct {
    Node *nodes;
    int n_nodes;
} Tree;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    
    if (nw < 24) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x54494E59) { fprintf(stderr, "bad weights: magic\n"); return 3; }
    int version = wb[4] | wb[5]<<8 | wb[6]<<16 | wb[7]<<24;
    if (version != 1) { fprintf(stderr, "bad weights: version\n"); return 3; }
    int n_trees = wb[8] | wb[9]<<8 | wb[10]<<16 | wb[11]<<24;
    int max_depth = wb[12] | wb[13]<<8 | wb[14]<<16 | wb[15]<<24;
    int n_classes = wb[16] | wb[17]<<8 | wb[18]<<16 | wb[19]<<24;
    int n_features = wb[20] | wb[21]<<8 | wb[22]<<16 | wb[23]<<24;
    
    if (n_classes != 10 || n_features != 64 || n_trees <= 0 || n_trees > 100) {
        fprintf(stderr, "bad weights: params\n"); return 3;
    }
    
    long offset = 24;
    Tree *trees = malloc(n_trees * sizeof(Tree));
    for (int t = 0; t < n_trees; t++) {
        if (offset + 4 > nw) { fprintf(stderr, "bad weights: tree header\n"); return 3; }
        int n_nodes = wb[offset] | wb[offset+1]<<8 | wb[offset+2]<<16 | wb[offset+3]<<24;
        offset += 4;
        if (n_nodes <= 0 || n_nodes > 1000) { fprintf(stderr, "bad weights: n_nodes\n"); return 3; }
        if (offset + (long)n_nodes * 11 > nw) { fprintf(stderr, "bad weights: tree data\n"); return 3; }
        
        trees[t].n_nodes = n_nodes;
        trees[t].nodes = malloc(n_nodes * sizeof(Node));
        for (int i = 0; i < n_nodes; i++) {
            Node *nd = &trees[t].nodes[i];
            nd->feature = wb[offset++];
            nd->threshold = wb[offset++];
            nd->left = wb[offset] | wb[offset+1]<<8 | wb[offset+2]<<16 | wb[offset+3]<<24; offset += 4;
            nd->right = wb[offset] | wb[offset+1]<<8 | wb[offset+2]<<16 | wb[offset+3]<<24; offset += 4;
            nd->leaf_class = wb[offset++];
        }
    }
    if (offset != nw) { fprintf(stderr, "bad weights: trailing bytes\n"); return 3; }
    
    int votes[10];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != n_features) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, n_features); return 3; }
        
        memset(votes, 0, sizeof(votes));
        for (int t = 0; t < n_trees; t++) {
            int node_idx = 0;
            while (1) {
                Node *nd = &trees[t].nodes[node_idx];
                if (nd->feature == 255) {
                    votes[nd->leaf_class]++;
                    break;
                }
                uint8_t val = xi[nd->feature];
                if (val <= nd->threshold) {
                    node_idx = nd->left;
                } else {
                    node_idx = nd->right;
                }
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < 10; c++) {
            if (votes[c] > votes[best]) best = c;
        }
        put_rec(stdout, &best, 1);
    }
    
    for (int t = 0; t < n_trees; t++) free(trees[t].nodes);
    free(trees);
    free(wb);
    free(x);
    return 0;
}
```