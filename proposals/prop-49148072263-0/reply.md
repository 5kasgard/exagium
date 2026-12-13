```hypothesis
Family: label-rf (random forest). The 8x8 optdigits pixels have strong local interactions that trees capture well; a small forest (20 trees, depth 10, sqrt(64) features per split) on raw 0–16 pixel values should exceed label-linear's 0.9613 accuracy while staying well below label-gbdt's 41k Ir/item. Failure: dev accuracy ≤ 0.965 or Ir/item ≥ 15000.
```

```python
"""Random forest for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Exports forest as flat binary."""
import json, math, struct, sys
import numpy as np

N_TREES = 20
MAX_DEPTH = 10
MIN_LEAF = 5
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class Node:
    __slots__ = ("feat", "thresh", "left", "right", "counts")
    def __init__(self, feat=-1, thresh=0, left=-1, right=-1, counts=None):
        self.feat = feat        # uint8 feature index
        self.thresh = thresh    # uint8 threshold (0-16)
        self.left = left        # int32 child index
        self.right = right      # int32 child index
        self.counts = counts    # uint32[10] class counts (leaf only)

def gini(counts):
    total = counts.sum()
    if total == 0: return 0.0
    p = counts / total
    return 1.0 - np.sum(p * p)

def build_tree(X, y, rng, depth=0):
    n, d = X.shape
    counts = np.bincount(y, minlength=10).astype(np.uint32)
    if depth >= MAX_DEPTH or n <= MIN_LEAF or counts.max() == n:
        return Node(counts=counts), 1
    # choose sqrt(d) features
    feat_idx = rng.choice(d, size=int(math.sqrt(d)), replace=False)
    best_gini = 1.0
    best_f = best_t = -1
    best_left = best_right = None
    for f in feat_idx:
        vals = X[:, f]
        # thresholds between unique values
        uniq = np.unique(vals)
        for t in uniq[:-1]:
            mask = vals <= t
            if mask.sum() == 0 or (~mask).sum() == 0:
                continue
            g = (mask.sum() * gini(np.bincount(y[mask], minlength=10)) +
                 (~mask).sum() * gini(np.bincount(y[~mask], minlength=10))) / n
            if g < best_gini:
                best_gini = g
                best_f, best_t = f, t
                best_left = mask
                best_right = ~mask
    if best_f == -1:
        return Node(counts=counts), 1
    left_node, left_sz = build_tree(X[best_left], y[best_left], rng, depth+1)
    right_node, right_sz = build_tree(X[best_right], y[best_right], rng, depth+1)
    # flatten: current node at index 0, then left subtree, then right subtree
    nodes = [Node(feat=best_f, thresh=best_t, left=1, right=1+left_sz)]
    nodes.append(left_node)
    # collect left subtree nodes recursively
    def flatten(node):
        flat = [node]
        if node.counts is None:
            flat.extend(flatten(nodes[node.left]))
            flat.extend(flatten(nodes[node.right]))
        return flat
    # Actually we need to build flat list in order. Let's do iterative.
    # Simpler: build tree as list of nodes in BFS order? But we need child indices.
    # We'll do a recursive function that returns flat list and size.
    pass  # We'll implement a proper flattening below.

# Re-implement build_tree to return flat list of nodes in pre-order (node, left, right)
def build_tree_flat(X, y, rng, depth=0):
    n, d = X.shape
    counts = np.bincount(y, minlength=10).astype(np.uint32)
    if depth >= MAX_DEPTH or n <= MIN_LEAF or counts.max() == n:
        return [Node(counts=counts)], 1
    feat_idx = rng.choice(d, size=int(math.sqrt(d)), replace=False)
    best_gini = 1.0
    best_f = best_t = -1
    best_left = best_right = None
    for f in feat_idx:
        vals = X[:, f]
        uniq = np.unique(vals)
        for t in uniq[:-1]:
            mask = vals <= t
            if mask.sum() == 0 or (~mask).sum() == 0:
                continue
            g = (mask.sum() * gini(np.bincount(y[mask], minlength=10)) +
                 (~mask).sum() * gini(np.bincount(y[~mask], minlength=10))) / n
            if g < best_gini:
                best_gini = g
                best_f, best_t = f, t
                best_left = mask
                best_right = ~mask
    if best_f == -1:
        return [Node(counts=counts)], 1
    left_nodes, left_sz = build_tree_flat(X[best_left], y[best_left], rng, depth+1)
    right_nodes, right_sz = build_tree_flat(X[best_right], y[best_right], rng, depth+1)
    root = Node(feat=best_f, thresh=best_t, left=1, right=1+left_sz)
    return [root] + left_nodes + right_nodes, 1 + left_sz + right_sz

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)
    forest = []
    for t in range(N_TREES):
        # bootstrap sample
        idx = rng.integers(0, len(X), len(X))
        nodes, _ = build_tree_flat(X[idx], y[idx], rng)
        forest.append(nodes)
    # Write binary: magic, n_trees, n_features, n_classes
    # Then for each tree: n_nodes, then each node:
    #   leaf: u8=1, then 10*u32 counts
    #   internal: u8=0, u8 feat, u8 thresh, i32 left, i32 right
    out = bytearray()
    out += struct.pack("<IIII", 0x52463100, N_TREES, d, C)
    for nodes in forest:
        out += struct.pack("<I", len(nodes))
        for nd in nodes:
            if nd.counts is not None:
                out += b'\x01'
                out += nd.counts.astype("<u4").tobytes()
            else:
                out += b'\x00'
                out += struct.pack("<BBii", nd.feat, nd.thresh, nd.left, nd.right)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Random forest inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes (0-16); output is one byte class (argmax summed counts). */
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
    int32_t left;
    int32_t right;
    uint32_t counts[10];
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x52463100) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t n_trees = wb[4] | wb[5]<<8 | wb[6]<<16 | wb[7]<<24;
    uint32_t d = wb[8] | wb[9]<<8 | wb[10]<<16 | wb[11]<<24;
    uint32_t C = wb[12] | wb[13]<<8 | wb[14]<<16 | wb[15]<<24;
    if (C != 10 || d != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }
    const unsigned char *p = wb + 16;
    Node **forest = malloc(n_trees * sizeof(Node*));
    uint32_t *tree_sizes = malloc(n_trees * sizeof(uint32_t));
    for (uint32_t t = 0; t < n_trees; t++) {
        if (p + 4 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        uint32_t sz = p[0] | p[1]<<8 | p[2]<<16 | p[3]<<24;
        p += 4;
        tree_sizes[t] = sz;
        forest[t] = malloc(sz * sizeof(Node));
        for (uint32_t i = 0; i < sz; i++) {
            if (p + 1 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
            uint8_t leaf = *p++;
            forest[t][i].is_leaf = leaf;
            if (leaf) {
                if (p + 40 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
                for (int c = 0; c < 10; c++) {
                    forest[t][i].counts[c] = p[0] | p[1]<<8 | p[2]<<16 | p[3]<<24;
                    p += 4;
                }
            } else {
                if (p + 9 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
                forest[t][i].feat = *p++;
                forest[t][i].thresh = *p++;
                forest[t][i].left = p[0] | p[1]<<8 | p[2]<<16 | (int32_t)p[3]<<24; p += 4;
                forest[t][i].right = p[0] | p[1]<<8 | p[2]<<16 | (int32_t)p[3]<<24; p += 4;
            }
        }
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    uint32_t votes[10];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        memset(votes, 0, sizeof(votes));
        for (uint32_t t = 0; t < n_trees; t++) {
            uint32_t node_idx = 0;
            while (1) {
                Node *nd = &forest[t][node_idx];
                if (nd->is_leaf) {
                    for (int c = 0; c < 10; c++) votes[c] += nd->counts[c];
                    break;
                }
                if (xi[nd->feat] <= nd->thresh) node_idx = nd->left;
                else node_idx = nd->right;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < 10; c++) if (votes[c] > votes[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```