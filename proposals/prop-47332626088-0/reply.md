```hypothesis
Family: label-rf (random forest of decision trees). Each tree uses bootstrap sampling and random feature subsets (sqrt(64)=8). Max depth 10, min samples leaf 5. Deterministic with fixed seed. Inference: majority vote over 10 trees. Should beat label-linear (0.9613) on optdigits because trees capture non-linear pixel interactions. If dev accuracy <= 0.9613 or instruction count > label-linear, the hypothesis fails.
```
```python
"""Random forest for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 42), single thread. Exports forest as binary:
uint32 magic=0x52464F52, n_trees, max_depth, n_features, n_classes.
Per tree: uint32 n_nodes, then n_nodes * Node (12 bytes):
  uint8 is_leaf; uint8 feature; uint8 threshold; uint8 pad;
  uint32 left; uint32 right.
For leaf: feature=class, threshold=0, left=right=0.
"""
import json, struct, sys
import numpy as np

SEED = 42
N_TREES = 10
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

def gini(y):
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, features, rng):
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    for feat in features:
        vals = X[:, feat]
        uniq = np.unique(vals)
        for thresh in uniq[:-1]:  # split <= thresh
            left = y[vals <= thresh]
            right = y[vals > thresh]
            if len(left) < MIN_SAMPLES_LEAF or len(right) < MIN_SAMPLES_LEAF:
                continue
            g = (len(left) * gini(left) + len(right) * gini(right)) / len(y)
            if g < best_gini:
                best_gini = g
                best_feat = feat
                best_thresh = thresh
    return best_feat, best_thresh, best_gini

def build_tree(X, y, depth, rng, n_features, n_classes):
    nodes = []  # each node: (is_leaf, feature, threshold, left, right)
    def recurse(idx, X_sub, y_sub, depth):
        if depth >= MAX_DEPTH or len(y_sub) < MIN_SAMPLES_LEAF or gini(y_sub) == 0.0:
            leaf_class = np.bincount(y_sub, minlength=n_classes).argmax()
            nodes.append((1, leaf_class, 0, 0, 0))
            return len(nodes) - 1
        # random feature subset
        features = rng.choice(n_features, MAX_FEATURES, replace=False)
        feat, thresh, _ = best_split(X_sub, y_sub, features, rng)
        if feat == -1:
            leaf_class = np.bincount(y_sub, minlength=n_classes).argmax()
            nodes.append((1, leaf_class, 0, 0, 0))
            return len(nodes) - 1
        left_mask = X_sub[:, feat] <= thresh
        right_mask = ~left_mask
        left_idx = recurse(len(nodes), X_sub[left_mask], y_sub[left_mask], depth + 1)
        right_idx = recurse(len(nodes), X_sub[right_mask], y_sub[right_mask], depth + 1)
        nodes.append((0, feat, thresh, left_idx, right_idx))
        return len(nodes) - 1
    recurse(0, X, y, 0)
    # nodes are in post-order; we need root at index 0. Reverse.
    nodes.reverse()
    # fix child indices: they were indices in the original list, now reversed.
    # map old index -> new index
    n = len(nodes)
    old_to_new = {old: n - 1 - old for old in range(n)}
    new_nodes = []
    for is_leaf, feat, thresh, left, right in nodes:
        if is_leaf:
            new_nodes.append((is_leaf, feat, thresh, 0, 0))
        else:
            new_nodes.append((is_leaf, feat, thresh, old_to_new[left], old_to_new[right]))
    return new_nodes

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    forest = []
    for _ in range(N_TREES):
        idx = rng.choice(n, n, replace=True)
        tree_nodes = build_tree(X[idx], y[idx], 0, rng, d, C)
        forest.append(tree_nodes)

    # serialize
    magic = 0x52464F52  # 'RFOR'
    out = bytearray()
    out += struct.pack("<5I", magic, N_TREES, MAX_DEPTH, d, C)
    for tree in forest:
        out += struct.pack("<I", len(tree))
        for is_leaf, feat, thresh, left, right in tree:
            out += struct.pack("<BBBBII", is_leaf, feat, thresh, 0, left, right)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Random forest inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the majority class (first max wins). */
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
    uint32_t left;
    uint32_t right;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x52464F52) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t n_trees = hdr[1], max_depth = hdr[2], d = hdr[3], C = hdr[4];
    if (d != 64 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }
    const unsigned char *p = wb + 20;
    const unsigned char *end = wb + nw;

    // read all trees into a flat array of nodes, with tree offsets
    Node **trees = malloc(n_trees * sizeof(Node *));
    uint32_t *tree_sizes = malloc(n_trees * sizeof(uint32_t));
    for (uint32_t t = 0; t < n_trees; t++) {
        if (p + 4 > end) { fprintf(stderr, "truncated tree header\n"); return 3; }
        uint32_t n_nodes = *(uint32_t *)p; p += 4;
        if (p + (long)n_nodes * 12 > end) { fprintf(stderr, "truncated tree nodes\n"); return 3; }
        trees[t] = (Node *)p;
        tree_sizes[t] = n_nodes;
        p += (long)n_nodes * 12;
    }
    if (p != end) { fprintf(stderr, "extra bytes in weights\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char *votes = malloc(C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        memset(votes, 0, C);
        for (uint32_t t = 0; t < n_trees; t++) {
            const Node *node = trees[t];
            while (!node->is_leaf) {
                if (xi[node->feature] <= node->threshold)
                    node = &trees[t][node->left];
                else
                    node = &trees[t][node->right];
            }
            votes[node->feature]++;
        }
        unsigned char best = 0;
        for (uint32_t c = 1; c < C; c++)
            if (votes[c] > votes[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```