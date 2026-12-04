```hypothesis
Family: label-forest (small random forest, 5 trees, max depth 10, sqrt(64)=8 features per split).
Why: 8x8 pixels are spatially correlated; axis-aligned splits on pixel counts capture local patterns better than a linear model.
Inference is ~50 integer comparisons/item (5 trees × depth 10), far cheaper than k-NN or GBDT, and competitive with label-linear.
Failure mode: if accuracy on dev does not exceed label-linear's 0.9613, the extra model complexity is not justified.
```
```python
"""label-forest: small random forest for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only."""
import json, struct, sys
import numpy as np

SEED = 1
N_TREES = 5
MAX_DEPTH = 10
MIN_SAMPLES_SPLIT = 2
MIN_SAMPLES_LEAF = 1
MAX_FEATURES = 8  # sqrt(64)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini(y):
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, rng, features):
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    parent_gini = gini(y)
    n = len(y)
    for f in features:
        vals = X[:, f]
        uniq = np.unique(vals)
        if len(uniq) <= 1:
            continue
        # thresholds midway between adjacent unique values
        threshs = (uniq[:-1] + uniq[1:]) // 2
        for t in threshs:
            left = y[vals <= t]
            right = y[vals > t]
            if len(left) < MIN_SAMPLES_LEAF or len(right) < MIN_SAMPLES_LEAF:
                continue
            w_left = len(left) / n
            w_right = len(right) / n
            g = w_left * gini(left) + w_right * gini(right)
            if g < best_gini:
                best_gini = g
                best_feat = f
                best_thresh = t
    if best_gini >= parent_gini - 1e-9:
        return -1, -1
    return best_feat, best_thresh

def build_tree(X, y, depth, rng, all_features):
    # leaf condition
    if depth >= MAX_DEPTH or len(y) < MIN_SAMPLES_SPLIT or len(np.unique(y)) == 1:
        # majority class (smallest on tie)
        vals, counts = np.unique(y, return_counts=True)
        return {"leaf": True, "class": int(vals[np.argmax(counts)])}
    # random feature subset
    features = rng.choice(all_features, size=min(MAX_FEATURES, len(all_features)), replace=False)
    feat, thresh = best_split(X, y, rng, features)
    if feat == -1:
        vals, counts = np.unique(y, return_counts=True)
        return {"leaf": True, "class": int(vals[np.argmax(counts)])}
    left_idx = X[:, feat] <= thresh
    right_idx = ~left_idx
    left = build_tree(X[left_idx], y[left_idx], depth + 1, rng, all_features)
    right = build_tree(X[right_idx], y[right_idx], depth + 1, rng, all_features)
    return {"leaf": False, "feat": int(feat), "thresh": int(thresh), "left": left, "right": right}

def tree_to_nodes(tree):
    """Serialize tree to flat list of nodes. Each node: (is_leaf, class/feat, thresh, left_idx, right_idx).
    Returns list of tuples and root index (0)."""
    nodes = []
    def dfs(t):
        idx = len(nodes)
        if t["leaf"]:
            nodes.append((1, t["class"], 0, 0, 0))
        else:
            # placeholder for children indices
            nodes.append((0, t["feat"], t["thresh"], 0, 0))
            left_idx = dfs(t["left"])
            right_idx = dfs(t["right"])
            # update current node with children indices
            nodes[idx] = (0, t["feat"], t["thresh"], left_idx, right_idx)
        return idx
    dfs(tree)
    return nodes

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    n, d = X.shape
    C = card["classes"]
    all_features = np.arange(d, dtype=np.int32)

    rng = np.random.default_rng(SEED)
    forest_nodes = []
    tree_roots = []  # always 0 per tree, but we store offsets
    for _ in range(N_TREES):
        # bootstrap sample
        idx = rng.integers(0, n, n)
        Xb, yb = X[idx], y[idx]
        tree = build_tree(Xb, yb, 0, rng, all_features)
        nodes = tree_to_nodes(tree)
        forest_nodes.append(nodes)

    # Write weights.bin
    # Header: magic (0x464F5246 'FORF'), n_trees, d, C, max_depth
    # Then for each tree: n_nodes, then nodes (each: uint8 is_leaf, uint8 class_or_feat, uint8 thresh, uint32 left, uint32 right)
    magic = 0x464F5246  # 'FORF'
    out = bytearray()
    out += struct.pack("<5I", magic, N_TREES, d, C, MAX_DEPTH)
    for nodes in forest_nodes:
        out += struct.pack("<I", len(nodes))
        for is_leaf, a, b, left, right in nodes:
            out += struct.pack("<BBBII", is_leaf, a, b, left, right)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-forest inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d from header). Output: one byte class per record. */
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
    uint8_t a;      // class if leaf, feature if internal
    uint8_t thresh; // threshold if internal
    uint32_t left;
    uint32_t right;
} Node;

typedef struct {
    uint32_t n_nodes;
    Node *nodes;
} Tree;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)w;
    if (hd[0] != 0x464F5246) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t n_trees = hd[1], d = hd[2], C = hd[3], max_depth = hd[4];
    if (d == 0 || C == 0 || C > 256 || n_trees == 0) { fprintf(stderr, "bad header\n"); return 3; }

    unsigned char *p = w + 20;
    long remaining = nw - 20;
    Tree *trees = malloc(n_trees * sizeof(Tree));
    for (uint32_t t = 0; t < n_trees; t++) {
        if (remaining < 4) { fprintf(stderr, "truncated weights\n"); return 3; }
        uint32_t n_nodes = *(uint32_t *)p;
        p += 4; remaining -= 4;
        if (remaining < (long)n_nodes * 12) { fprintf(stderr, "truncated weights\n"); return 3; }
        trees[t].n_nodes = n_nodes;
        trees[t].nodes = (Node *)p;
        p += n_nodes * 12;
        remaining -= n_nodes * 12;
    }
    if (remaining != 0) { fprintf(stderr, "extra bytes in weights\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char votes[256]; // max 256 classes

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        memset(votes, 0, C);
        for (uint32_t t = 0; t < n_trees; t++) {
            uint32_t node_idx = 0;
            while (1) {
                Node nd = trees[t].nodes[node_idx];
                if (nd.is_leaf) {
                    votes[nd.a]++;
                    break;
                } else {
                    if (xi[nd.a] <= nd.thresh) node_idx = nd.left;
                    else node_idx = nd.right;
                }
            }
        }
        unsigned char best = 0;
        for (uint32_t c = 1; c < C; c++)
            if (votes[c] > votes[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```