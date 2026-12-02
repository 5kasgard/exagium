```hypothesis
Random Forest (label-rf) with 20 trees of max depth 10. Trees capture pixel interactions that linear models miss, while majority-vote inference stays fast (only ~200 node visits/item). If dev accuracy ≤ 0.965, the ensemble is too weak to beat label-linear.
```
```python
import json, struct, sys, math
import numpy as np

SEED = 1
N_TREES = 20
MAX_DEPTH = 10
MIN_SAMPLES_SPLIT = 5
MIN_SAMPLES_LEAF = 2
MAX_FEATURES = 8  # sqrt(64)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class Node:
    __slots__ = ("feature", "threshold", "left", "right", "label")
    def __init__(self, feature=-1, threshold=0.0, left=-1, right=-1, label=0):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.label = label

def gini(y):
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, rng, n_features):
    n_samples, n_feats = X.shape
    if n_samples < MIN_SAMPLES_SPLIT:
        return None, None
    feat_idx = rng.choice(n_feats, n_features, replace=False)
    best_gini = 1.0
    best_feat = -1
    best_thr = 0.0
    for f in feat_idx:
        vals = np.unique(X[:, f])
        if len(vals) <= 1:
            continue
        thresholds = (vals[:-1] + vals[1:]) * 0.5
        for thr in thresholds:
            left = y[X[:, f] <= thr]
            right = y[X[:, f] > thr]
            if len(left) < MIN_SAMPLES_LEAF or len(right) < MIN_SAMPLES_LEAF:
                continue
            g = (len(left) * gini(left) + len(right) * gini(right)) / n_samples
            if g < best_gini:
                best_gini = g
                best_feat = f
                best_thr = thr
    return best_feat, best_thr

def build_tree(X, y, depth, rng):
    node = Node()
    if depth >= MAX_DEPTH or len(y) < MIN_SAMPLES_SPLIT:
        node.label = np.bincount(y).argmax()
        return node
    feat, thr = best_split(X, y, rng, MAX_FEATURES)
    if feat is None:
        node.label = np.bincount(y).argmax()
        return node
    node.feature = feat
    node.threshold = thr
    left_mask = X[:, feat] <= thr
    right_mask = ~left_mask
    node.left = len(nodes)
    nodes.append(Node())
    build_tree(X[left_mask], y[left_mask], depth + 1, rng)
    node.right = len(nodes)
    nodes.append(Node())
    build_tree(X[right_mask], y[right_mask], depth + 1, rng)
    return node

def tree_to_bytes(nodes):
    out = bytearray()
    for nd in nodes:
        out += struct.pack("<h f i i B 3x", nd.feature, nd.threshold, nd.left, nd.right, nd.label)
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float32)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]

    rng = np.random.default_rng(SEED)
    all_trees_bytes = bytearray()
    tree_node_counts = []

    for t in range(N_TREES):
        global nodes
        nodes = [Node()]
        idx = rng.choice(len(X), len(X), replace=True)
        build_tree(X[idx], y[idx], 0, rng)
        tree_bytes = tree_to_bytes(nodes)
        tree_node_counts.append(len(nodes))
        all_trees_bytes += tree_bytes

    magic = 0x52465354  # "RFST"
    header = struct.pack("<4I", magic, N_TREES, d, C)
    counts = struct.pack(f"<{N_TREES}I", *tree_node_counts)
    open(sys.argv[4], "wb").write(header + counts + all_trees_bytes)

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

typedef struct { int16_t feature; float threshold; int32_t left; int32_t right; uint8_t label; } Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x52465354) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t n_trees = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    uint32_t d = wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24;
    uint32_t C = wb[12] | wb[13] << 8 | wb[14] << 16 | wb[15] << 24;
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }

    const unsigned char *ptr = wb + 16;
    uint32_t *node_counts = (uint32_t *)ptr; ptr += 4 * n_trees;
    Node **trees = malloc(n_trees * sizeof(Node *));
    for (uint32_t t = 0; t < n_trees; t++) {
        trees[t] = (Node *)ptr;
        ptr += node_counts[t] * sizeof(Node);
    }
    if (ptr != wb + nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    uint8_t *votes = malloc(C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != (int)d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        memset(votes, 0, C);
        for (uint32_t t = 0; t < n_trees; t++) {
            const Node *node = trees[t];
            while (node->feature != -1) {
                float val = xi[node->feature];
                node = (val <= node->threshold) ? &node[node->left] : &node[node->right];
            }
            votes[node->label]++;
        }
        uint8_t best = 0;
        for (uint32_t c = 1; c < C; c++) if (votes[c] > votes[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```