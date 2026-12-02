```hypothesis
Random Forest (label-rf) with 20 trees, max depth 15, √64=8 features per split. Bagging reduces variance of deep trees; optdigits' 64 ordinal pixel features suit axis-aligned splits. Inference is embarrassingly parallel across trees (here sequential) and faster than GBDT's sequential dependency. Expect ~0.975 dev accuracy. If accuracy < 0.965, it fails to beat label-linear meaningfully.
```
```python
"""Random Forest for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x52465354, n_trees, max_depth, n_features, n_classes;
per tree: n_nodes, then per node (uint8 feat, uint8 thresh, int32 left, int32 right, uint8 leaf_class)."""
import json, struct, sys
import numpy as np

N_TREES = 20
MAX_DEPTH = 15
MIN_SAMPLES_SPLIT = 5
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class Node:
    __slots__ = ("feat", "thresh", "left", "right", "leaf_class")
    def __init__(self):
        self.feat = 255
        self.thresh = 0
        self.left = -1
        self.right = -1
        self.leaf_class = 255

def gini(y, classes):
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, feat_indices, classes, rng):
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    n_samples = len(y)
    parent_gini = gini(y, classes)
    for f in feat_indices:
        vals = X[:, f]
        uniq = np.unique(vals)
        if len(uniq) <= 1:
            continue
        thresholds = (uniq[:-1] + uniq[1:]) / 2.0
        for t in thresholds:
            mask = vals <= t
            if mask.sum() < MIN_SAMPLES_SPLIT or (~mask).sum() < MIN_SAMPLES_SPLIT:
                continue
            g = (mask.sum() * gini(y[mask], classes) + (~mask).sum() * gini(y[~mask], classes)) / n_samples
            if g < best_gini:
                best_gini = g
                best_feat = f
                best_thresh = t
    if best_feat == -1 or best_gini >= parent_gini:
        return -1, -1
    return best_feat, best_thresh

def build_tree(X, y, depth, classes, rng, n_features):
    node = Node()
    if depth >= MAX_DEPTH or len(y) < MIN_SAMPLES_SPLIT or len(np.unique(y)) == 1:
        node.leaf_class = np.bincount(y, minlength=len(classes)).argmax()
        return node
    feat_indices = rng.choice(n_features, size=int(np.sqrt(n_features)), replace=False)
    feat, thresh = best_split(X, y, feat_indices, classes, rng)
    if feat == -1:
        node.leaf_class = np.bincount(y, minlength=len(classes)).argmax()
        return node
    mask = X[:, feat] <= thresh
    node.feat = feat
    node.thresh = int(np.floor(thresh))
    node.left = build_tree(X[mask], y[mask], depth + 1, classes, rng, n_features)
    node.right = build_tree(X[~mask], y[~mask], depth + 1, classes, rng, n_features)
    return node

def flatten_tree(node, nodes_list):
    idx = len(nodes_list)
    nodes_list.append(node)
    if node.leaf_class == 255:
        node.left = flatten_tree(node.left, nodes_list)
        node.right = flatten_tree(node.right, nodes_list)
    return idx

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_samples, n_features = X.shape
    classes = np.arange(card["classes"])
    rng = np.random.default_rng(SEED)

    all_trees_nodes = []
    for t in range(N_TREES):
        idx = rng.choice(n_samples, n_samples, replace=True)
        X_boot, y_boot = X[idx], y[idx]
        tree_root = build_tree(X_boot, y_boot, 0, classes, rng, n_features)
        nodes = []
        flatten_tree(tree_root, nodes)
        all_trees_nodes.append(nodes)

    # Serialize
    out = bytearray()
    out += struct.pack("<5I", 0x52465354, N_TREES, MAX_DEPTH, n_features, card["classes"])
    for nodes in all_trees_nodes:
        out += struct.pack("<I", len(nodes))
        for nd in nodes:
            left = nd.left if nd.leaf_class == 255 else -1
            right = nd.right if nd.leaf_class == 255 else -1
            out += struct.pack("<BBiiB", nd.feat, nd.thresh, left, right, nd.leaf_class)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Random Forest inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, majority vote class (first max wins). */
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

typedef struct { uint8_t feat, thresh; int32_t left, right; uint8_t leaf_class; } Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x52465354) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t n_trees = hdr[1], max_depth = hdr[2], n_features = hdr[3], n_classes = hdr[4];
    if (n_classes < 1 || n_classes > 256) { fprintf(stderr, "bad n_classes\n"); return 3; }
    uint8_t *p = wb + 20;
    Node **trees = malloc(n_trees * sizeof(Node *));
    uint32_t *tree_sizes = malloc(n_trees * sizeof(uint32_t));
    for (uint32_t t = 0; t < n_trees; t++) {
        if (p + 4 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        uint32_t sz = *(uint32_t *)p; p += 4;
        tree_sizes[t] = sz;
        if (p + sz * 13 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        trees[t] = (Node *)p;
        p += sz * 13;
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    uint16_t *votes = calloc(n_classes, sizeof(uint16_t));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != (int)n_features) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, n_features); return 3; }
        memset(votes, 0, n_classes * sizeof(uint16_t));
        for (uint32_t t = 0; t < n_trees; t++) {
            uint32_t node_idx = 0;
            while (1) {
                Node *nd = &trees[t][node_idx];
                if (nd->leaf_class != 255) {
                    votes[nd->leaf_class]++;
                    break;
                }
                uint8_t val = xi[nd->feat];
                node_idx = (val <= nd->thresh) ? nd->left : nd->right;
            }
        }
        unsigned char best = 0;
        for (uint32_t c = 1; c < n_classes; c++) if (votes[c] > votes[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```