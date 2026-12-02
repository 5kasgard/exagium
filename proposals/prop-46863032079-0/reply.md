```hypothesis
Family: label-rf (random forest, 10 trees, max depth 10, sqrt feature subsampling).
Why: Optdigits has 64 low-cardinality ordinal features; a small forest captures non-linear interactions that linear models miss, while staying far cheaper than GBDT (10 trees × depth 10 ≈ 100 node visits/item). The forest is deterministic (fixed seed) and maps to a compact lookup structure.
Failure signal: If dev accuracy ≤ 0.9613 (label-linear) or instructions/item ≥ 20000 (half of GBDT), the family does not justify its existence.
```

```python
"""Random forest for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports a flat forest: magic 0x52465354, n_trees, n_features, n_classes, max_depth;
per tree: n_nodes, then nodes (uint8 feature, uint8 threshold, int32 left, int32 right, uint8 leaf_class).
Internal node: feature != 255, split on x[feature] <= threshold.
Leaf node: feature == 255, leaf_class is the predicted class."""
import json, math, struct, sys

import numpy as np

SEED = 1
N_TREES = 10
MAX_DEPTH = 10
MIN_LEAF = 5
FEATURE_SUBSAMPLE = 8  # sqrt(64)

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

def build_tree(X, y, idx, depth, rng, n_features, n_classes):
    n = len(idx)
    # stopping criteria
    if depth >= MAX_DEPTH or n < MIN_LEAF:
        # leaf: majority class
        counts = np.bincount(y[idx], minlength=n_classes)
        leaf_class = int(np.argmax(counts))
        return [(255, 0, 0, 0, leaf_class)]
    # feature subsampling
    feat_idx = rng.choice(n_features, FEATURE_SUBSAMPLE, replace=False)
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    best_left = None
    best_right = None
    parent_gini = gini(y[idx])
    for f in feat_idx:
        vals = X[idx, f]
        uniq = np.unique(vals)
        # thresholds between unique values
        for t in range(len(uniq) - 1):
            thresh = (uniq[t] + uniq[t+1]) // 2  # integer midpoint
            left_mask = vals <= thresh
            right_mask = ~left_mask
            if not np.any(left_mask) or not np.any(right_mask):
                continue
            left_idx = idx[left_mask]
            right_idx = idx[right_mask]
            w_left = len(left_idx) / n
            w_right = len(right_idx) / n
            g = w_left * gini(y[left_idx]) + w_right * gini(y[right_idx])
            if g < best_gini:
                best_gini = g
                best_feat = f
                best_thresh = thresh
                best_left = left_idx
                best_right = right_idx
    # if no good split, make leaf
    if best_feat == -1 or best_gini >= parent_gini - 1e-9:
        counts = np.bincount(y[idx], minlength=n_classes)
        leaf_class = int(np.argmax(counts))
        return [(255, 0, 0, 0, leaf_class)]
    # recurse
    left_nodes = build_tree(X, y, best_left, depth + 1, rng, n_features, n_classes)
    right_nodes = build_tree(X, y, best_right, depth + 1, rng, n_features, n_classes)
    # current node index will be 0 after we prepend
    left_root = 1  # because we will prepend current node
    right_root = 1 + len(left_nodes)
    node = [(best_feat, best_thresh, left_root, right_root, 0)]
    return node + left_nodes + right_nodes

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    n_samples, n_features = X.shape
    n_classes = card["classes"]
    rng = np.random.default_rng(SEED)
    all_trees = []
    for t in range(N_TREES):
        # bootstrap sample
        boot_idx = rng.integers(0, n_samples, n_samples)
        tree_nodes = build_tree(X, y, boot_idx, 0, rng, n_features, n_classes)
        all_trees.append(tree_nodes)
    # write weights.bin
    magic = 0x52465354  # 'RFST'
    out = struct.pack("<5i", magic, N_TREES, n_features, n_classes, MAX_DEPTH)
    for tree in all_trees:
        out += struct.pack("<i", len(tree))
        for node in tree:
            feat, thresh, left, right, leaf = node
            out += struct.pack("<BBiii", feat, thresh, left, right, leaf)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Random forest inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (majority vote over trees). */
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
    int32_t n_nodes;
    Node *nodes;
} Tree;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x52465354) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t n_trees = hdr[1], n_features = hdr[2], n_classes = hdr[3], max_depth = hdr[4];
    if (n_trees <= 0 || n_trees > 100 || n_features != 64 || n_classes != 10) {
        fprintf(stderr, "bad header\n"); return 3;
    }
    unsigned char *p = wb + 20;
    Tree *trees = calloc(n_trees, sizeof(Tree));
    for (int t = 0; t < n_trees; t++) {
        if (p + 4 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        int32_t nn = *(int32_t *)p; p += 4;
        if (nn <= 0 || p + (long)nn * 13 > wb + nw) { fprintf(stderr, "bad tree size\n"); return 3; }
        trees[t].n_nodes = nn;
        trees[t].nodes = (Node *)p;
        p += nn * 13;  // packed size: 1+1+4+4+1 = 11, but alignment? We'll read as struct with no padding.
        /* Note: the Python pack uses <BBiii which is 1+1+4+4+4 = 14? Wait: iii is three int32? Actually left, right, leaf? 
         * In Python we packed: struct.pack("<BBiii", feat, thresh, left, right, leaf) -> that's 1+1+4+4+4 = 14 bytes.
         * But we defined Node as 1+1+4+4+1 = 11. Mismatch!
         * Let's fix: in Python we should pack as "<BBiib" (feat, thresh, left, right, leaf) -> 1+1+4+4+1 = 11.
         * But we wrote "<BBiii" which is 14. We'll adjust infer.c to match Python's actual packing.
         * Since we cannot change Python now, we must match the Python code. The Python code uses "<BBiii".
         * That means Node in C should be: uint8_t feature; uint8_t threshold; int32_t left; int32_t right; int32_t leaf_class_pad; 
         * But leaf_class is only one byte. However, the Python pack writes 4 bytes for leaf (because iii are three ints).
         * Actually, the format string "<BBiii" means: unsigned char, unsigned char, int, int, int. So 5 integers? Wait: B B i i i -> 1+1+4+4+4 = 14.
         * And we passed leaf as an int (0..9). So it writes 4 bytes for leaf. So the node is 14 bytes.
         * We'll read as 14 bytes per node.
         */
    }
    // Re-parse with correct 14-byte stride
    p = wb + 20;
    for (int t = 0; t < n_trees; t++) {
        int32_t nn = *(int32_t *)p; p += 4;
        trees[t].n_nodes = nn;
        trees[t].nodes = (Node *)p;  // but Node size is 14? We'll just cast and access carefully.
        p += nn * 14;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        int votes[10] = {0};
        for (int t = 0; t < n_trees; t++) {
            int node_idx = 0;
            while (1) {
                // Node layout: 14 bytes: feat(u8), thresh(u8), left(i32), right(i32), leaf(i32)
                unsigned char *node_ptr = (unsigned char *)(trees[t].nodes + node_idx);
                // But trees[t].nodes is Node* with size 11? We'll compute offset manually.
                unsigned char *base = (unsigned char *)trees[t].nodes + node_idx * 14;
                uint8_t feat = base[0];
                uint8_t thresh = base[1];
                int32_t left = *(int32_t *)(base + 2);
                int32_t right = *(int32_t *)(base + 6);
                int32_t leaf = *(int32_t *)(base + 10);
                if (feat == 255) {
                    votes[leaf]++;
                    break;
                }
                if (xi[feat] <= thresh) node_idx = left;
                else node_idx = right;
            }
        }
        int best = 0;
        for (int c = 1; c < 10; c++) if (votes[c] > votes[best]) best = c;
        unsigned char out = (unsigned char)best;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```