```hypothesis
Family: label-tree (single decision tree on raw byte features). The Adult task has 14 byte features (ordinal quantiles + categorical indices) where a shallow tree can capture non-linear interactions (e.g., education × occupation) that a linear model misses. A depth-8 tree with ~200 nodes evaluates in ~10 integer comparisons per record, far cheaper than label-linear's 14×256 float adds. If dev accuracy ≤ 0.852 (label-linear) or inference cost > 2000 Ir/item, the hypothesis fails.
```

```python
"""label-tree: single decision tree on raw byte features for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes nothing; splits on feature <= threshold (0-254). Hyperparameters chosen on last 20% of train.in."""
import json, math, struct, sys
import numpy as np

SEED = 1
MAX_DEPTH_GRID = [5, 6, 7, 8, 9, 10]
MIN_LEAF_GRID = [1, 5, 10, 20, 50]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini(n0, n1):
    n = n0 + n1
    if n == 0:
        return 0.0
    p = n1 / n
    return 2.0 * p * (1.0 - p)

def build_tree(X, y, idx, max_depth, min_leaf, depth=0):
    """returns (nodes_list, root_index) where nodes_list is list of dicts"""
    n = len(idx)
    n1 = int(y[idx].sum())
    n0 = n - n1
    # stopping criteria
    if depth >= max_depth or n < min_leaf or n0 == 0 or n1 == 0:
        leaf_class = 1 if n1 >= n0 else 0
        return [{"feature": 255, "threshold": leaf_class, "left": 0, "right": 0}], 0

    best_gain = -1.0
    best_feat = -1
    best_thresh = -1
    parent_gini = gini(n0, n1)

    # For each feature, compute histograms
    for feat in range(X.shape[1]):
        vals = X[idx, feat]
        # histogram of class counts per value (0-255)
        hist0 = np.bincount(vals[y[idx] == 0], minlength=256)
        hist1 = np.bincount(vals[y[idx] == 1], minlength=256)
        # prefix sums for thresholds 0..254
        pref0 = np.cumsum(hist0[:-1])  # up to threshold t inclusive
        pref1 = np.cumsum(hist1[:-1])
        left_n = pref0 + pref1
        right_n = n - left_n
        # avoid empty splits
        valid = (left_n > 0) & (right_n > 0)
        if not np.any(valid):
            continue
        left_n1 = pref1
        left_n0 = pref0
        right_n1 = n1 - left_n1
        right_n0 = n0 - left_n0
        left_gini = 2.0 * (left_n1 / left_n) * (left_n0 / left_n)
        right_gini = 2.0 * (right_n1 / right_n) * (right_n0 / right_n)
        weighted_gini = (left_n * left_gini + right_n * right_gini) / n
        gain = parent_gini - weighted_gini
        # find best threshold for this feature
        t = np.argmax(gain * valid)  # first max if tie
        if gain[t] > best_gain:
            best_gain = gain[t]
            best_feat = feat
            best_thresh = t

    if best_gain <= 0 or best_feat == -1:
        leaf_class = 1 if n1 >= n0 else 0
        return [{"feature": 255, "threshold": leaf_class, "left": 0, "right": 0}], 0

    # split indices
    mask = X[idx, best_feat] <= best_thresh
    left_idx = idx[mask]
    right_idx = idx[~mask]

    # build children recursively
    left_nodes, left_root = build_tree(X, y, left_idx, max_depth, min_leaf, depth + 1)
    right_nodes, right_root = build_tree(X, y, right_idx, max_depth, min_leaf, depth + 1)

    # combine: current node first, then left subtree, then right subtree
    cur_node = {"feature": best_feat, "threshold": best_thresh,
                "left": 1, "right": 1 + len(left_nodes)}
    nodes = [cur_node] + left_nodes + right_nodes
    return nodes, 0

def evaluate_tree(X, y, idx, nodes):
    correct = 0
    for i in idx:
        node = 0
        while True:
            nd = nodes[node]
            if nd["feature"] == 255:
                pred = nd["threshold"]
                break
            if X[i, nd["feature"]] <= nd["threshold"]:
                node = nd["left"]
            else:
                node = nd["right"]
        if pred == y[i]:
            correct += 1
    return correct / len(idx)

def nodes_to_bytes(nodes):
    """serialize nodes to bytes: magic, num_nodes, then per node: u8 feat, u8 thresh, u32 left, u32 right"""
    magic = 0x54524545  # "TREE"
    n = len(nodes)
    out = struct.pack("<II", magic, n)
    for nd in nodes:
        out += struct.pack("<BBII", nd["feature"], nd["threshold"], nd["left"], nd["right"])
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    n = len(y)
    # tuning split: last 20%
    split = int(0.8 * n)
    train_idx = np.arange(split)
    tune_idx = np.arange(split, n)

    rng = np.random.default_rng(SEED)
    # shuffle training indices for stochasticity? No, deterministic. But we can shuffle once with fixed seed for tie-breaking in splits? Not needed.
    best_acc = -1.0
    best_params = None
    best_nodes = None

    for max_depth in MAX_DEPTH_GRID:
        for min_leaf in MIN_LEAF_GRID:
            nodes, _ = build_tree(X, y, train_idx, max_depth, min_leaf)
            acc = evaluate_tree(X, y, tune_idx, nodes)
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_leaf)
                best_nodes = nodes

    # retrain on all data with best params
    max_depth, min_leaf = best_params
    nodes, _ = build_tree(X, y, np.arange(n), max_depth, min_leaf)
    out = nodes_to_bytes(nodes)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (d=14). Output: 1 byte class (0 or 1). */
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

typedef struct { uint8_t feature; uint8_t threshold; uint32_t left; uint32_t right; } Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    uint32_t nnodes = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    if (magic != 0x54524545 || nw != 8 + (long)nnodes * 10) { fprintf(stderr, "bad weights\n"); return 3; }
    Node *nodes = (Node *)(wb + 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    const int d = 14;  // fixed by card
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        uint32_t node = 0;
        while (1) {
            Node nd = nodes[node];
            if (nd.feature == 255) {
                put_rec(stdout, &nd.threshold, 1);
                break;
            }
            if (xi[nd.feature] <= nd.threshold) node = nd.left;
            else node = nd.right;
        }
    }
    return 0;
}
```