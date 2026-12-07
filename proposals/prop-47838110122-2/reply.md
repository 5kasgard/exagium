```hypothesis
A random forest (bagged decision trees) on the raw 14-byte records: ordinal features split by threshold, categorical by single-value equality. It captures non-linear interactions that logistic regression misses, while remaining extremely fast at inference (shallow trees, no floating-point math in hot path). Tuned on the last 20% of train.in (n_trees, max_depth, min_leaf, max_features). If dev accuracy ≤ 0.8524 or Ir/item > 1000, the model does not justify its complexity over label-linear.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 12345

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini(y):
    if len(y) == 0: return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, idx, feat_types, max_features, rng):
    n, d = X.shape
    if len(idx) == 0: return None
    parent_gini = gini(y[idx])
    best_gain = -1.0
    best_feat = best_thresh = best_cat = None
    best_left = best_right = None

    features = rng.choice(d, size=min(max_features, d), replace=False)
    for f in features:
        col = X[idx, f]
        if feat_types[f] == "ordinal":
            # thresholds are midpoints between observed values
            vals = np.unique(col)
            if len(vals) <= 1: continue
            threshes = (vals[:-1] + vals[1:]) // 2
            for t in threshes:
                left = idx[col <= t]
                right = idx[col > t]
                if len(left) == 0 or len(right) == 0: continue
                gain = parent_gini - (len(left)/len(idx))*gini(y[left]) - (len(right)/len(idx))*gini(y[right])
                if gain > best_gain:
                    best_gain = gain
                    best_feat = f
                    best_thresh = t
                    best_cat = False
                    best_left, best_right = left, right
        else:  # categorical
            vals = np.unique(col)
            for v in vals:
                left = idx[col == v]
                right = idx[col != v]
                if len(left) == 0 or len(right) == 0: continue
                gain = parent_gini - (len(left)/len(idx))*gini(y[left]) - (len(right)/len(idx))*gini(y[right])
                if gain > best_gain:
                    best_gain = gain
                    best_feat = f
                    best_thresh = v
                    best_cat = True
                    best_left, best_right = left, right
    if best_gain <= 0: return None
    return best_feat, best_thresh, best_cat, best_left, best_right

class Node:
    __slots__ = ("feat", "thresh", "is_cat", "left", "right", "probs")
    def __init__(self, feat=None, thresh=None, is_cat=None, left=None, right=None, probs=None):
        self.feat = feat; self.thresh = thresh; self.is_cat = is_cat
        self.left = left; self.right = right; self.probs = probs

def build_tree(X, y, idx, feat_types, max_depth, min_leaf, max_features, rng, depth=0):
    if depth == max_depth or len(idx) < 2 * min_leaf:
        counts = np.bincount(y[idx], minlength=2)
        return Node(probs=counts.astype(np.float32) / len(idx))
    split = best_split(X, y, idx, feat_types, max_features, rng)
    if split is None:
        counts = np.bincount(y[idx], minlength=2)
        return Node(probs=counts.astype(np.float32) / len(idx))
    feat, thresh, is_cat, left_idx, right_idx = split
    if len(left_idx) < min_leaf or len(right_idx) < min_leaf:
        counts = np.bincount(y[idx], minlength=2)
        return Node(probs=counts.astype(np.float32) / len(idx))
    left = build_tree(X, y, left_idx, feat_types, max_depth, min_leaf, max_features, rng, depth+1)
    right = build_tree(X, y, right_idx, feat_types, max_depth, min_leaf, max_features, rng, depth+1)
    return Node(feat=feat, thresh=thresh, is_cat=is_cat, left=left, right=right)

def serialize_tree(root):
    nodes = []
    def dfs(node):
        idx = len(nodes)
        if node.probs is not None:
            nodes.append((1, 0, 0, 0, 0, node.probs[0], node.probs[1]))
        else:
            left_idx = dfs(node.left)
            right_idx = dfs(node.right)
            nodes.append((0, node.feat, int(node.is_cat), node.thresh, left_idx, right_idx, 0.0))
        return idx
    dfs(root)
    return nodes

def eval_accuracy(trees, X, y):
    n = X.shape[0]
    preds = np.zeros(n, dtype=np.int64)
    for i in range(n):
        probs = np.zeros(2, dtype=np.float32)
        for tnodes in trees:
            node_idx = 0
            while True:
                node = tnodes[node_idx]
                if node[0] == 1:  # leaf
                    probs += node[5:7]
                    break
                f, is_cat, thresh, left, right = node[1], node[2], node[3], node[4], node[5]
                if (is_cat and X[i, f] == thresh) or (not is_cat and X[i, f] <= thresh):
                    node_idx = left
                else:
                    node_idx = right
        preds[i] = 0 if probs[0] >= probs[1] else 1
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    feat_types = card["input"]["types"]
    n = X.shape[0]
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)

    # hyperparameter grid
    param_grid = [
        {"n_trees": 10, "max_depth": 8, "min_leaf": 5, "max_features": 4},
        {"n_trees": 20, "max_depth": 10, "min_leaf": 5, "max_features": 4},
        {"n_trees": 30, "max_depth": 12, "min_leaf": 10, "max_features": 5},
        {"n_trees": 15, "max_depth": 10, "min_leaf": 5, "max_features": 3},
    ]
    best_acc = -1.0
    best_params = None
    base_rng = np.random.default_rng(SEED)
    for i, params in enumerate(param_grid):
        rng = np.random.default_rng(SEED + i)
        trees = []
        for t in range(params["n_trees"]):
            boot = rng.choice(train_idx, size=len(train_idx), replace=True)
            tree = build_tree(X, y, boot, feat_types, params["max_depth"], params["min_leaf"], params["max_features"], rng)
            trees.append(serialize_tree(tree))
        acc = eval_accuracy(trees, X[tune_idx], y[tune_idx])
        if acc > best_acc:
            best_acc = acc
            best_params = params
    # final training on all data
    rng = np.random.default_rng(SEED)
    final_trees = []
    for t in range(best_params["n_trees"]):
        boot = rng.choice(n, size=n, replace=True)
        tree = build_tree(X, y, boot, feat_types, best_params["max_depth"], best_params["min_leaf"], best_params["max_features"], rng)
        final_trees.append(serialize_tree(tree))

    # write weights.bin
    # magic: 0x52465354 ("RFST")
    # header: num_trees, num_features, num_classes
    # per tree: num_nodes, then nodes (each: type, feat, is_cat, thresh, left, right, prob0, prob1)
    out = bytearray()
    out += struct.pack("<I", 0x52465354)
    out += struct.pack("<III", len(final_trees), X.shape[1], 2)
    for tnodes in final_trees:
        out += struct.pack("<I", len(tnodes))
        for node in tnodes:
            if node[0] == 1:  # leaf
                out += struct.pack("<BBBBiiff", 1, 0, 0, 0, 0, 0, node[5], node[6])
            else:
                out += struct.pack("<BBBBiii", 0, node[1], node[2], node[3], node[4], node[5], 0.0, 0.0)  # last two floats ignored
    open(sys.argv[4], "wb").write(out)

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

typedef struct {
    uint8_t is_leaf;
    uint8_t feat;
    uint8_t is_cat;
    uint8_t thresh;
    int32_t left;
    int32_t right;
    float prob0;
    float prob1;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)w;
    if (hd[0] != 0x52465354) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t n_trees = hd[1], n_feats = hd[2], n_classes = hd[3];
    if (n_classes != 2 || n_feats != 14) { fprintf(stderr, "bad header\n"); return 3; }
    uint8_t *ptr = w + 16;
    Node **trees = malloc(n_trees * sizeof(Node *));
    uint32_t *tree_sizes = malloc(n_trees * sizeof(uint32_t));
    for (uint32_t t = 0; t < n_trees; t++) {
        if (ptr + 4 > w + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        uint32_t nn = *(uint32_t *)ptr; ptr += 4;
        tree_sizes[t] = nn;
        trees[t] = (Node *)ptr;
        ptr += nn * sizeof(Node);
    }
    if (ptr != w + nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != n_feats) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, n_feats); return 3; }
        float prob0 = 0.0f, prob1 = 0.0f;
        for (uint32_t t = 0; t < n_trees; t++) {
            Node *nodes = trees[t];
            uint32_t idx = 0;
            while (1) {
                Node nd = nodes[idx];
                if (nd.is_leaf) {
                    prob0 += nd.prob0;
                    prob1 += nd.prob1;
                    break;
                }
                uint8_t xv = xi[nd.feat];
                if (nd.is_cat) {
                    idx = (xv == nd.thresh) ? nd.left : nd.right;
                } else {
                    idx = (xv <= nd.thresh) ? nd.left : nd.right;
                }
            }
        }
        unsigned char best = (prob0 >= prob1) ? 0 : 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```