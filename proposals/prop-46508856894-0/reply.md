```hypothesis
Family: label-rf (small random forest). Tabular data with mixed ordinal/categorical features often benefits from non-linear splits. A forest of 10–20 shallow trees (max depth 8–12) should capture interactions that linear models miss, while inference stays fast (O(trees × depth) per item). We tune n_trees, max_depth, min_samples_leaf on the last 20% of train.in, then train on all data. If dev accuracy ≤ 0.8524 (label-linear) the hypothesis fails.
```
```python
"""label-rf: Random forest for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 42), single thread, stdlib + numpy only.
Encodes ordinal as z-score, categorical as one-hot (like label-linear) but trains a forest.
Exports weights as flat arrays: magic 0x5246544C, n_trees, n_features, n_classes, max_depth;
per tree: n_nodes, then nodes (int32 left, right; float value; uint8 feature, threshold; uint16 pad)."""
import json, math, struct, sys
import numpy as np

SEED = 42
# Hyperparameter grid searched on tuning split (last 20% of train.in)
GRID = {
    "n_trees": [10, 20, 30],
    "max_depth": [8, 10, 12],
    "min_samples_leaf": [1, 5, 10],
    "max_features": [3, 4, 5],   # sqrt(14) ≈ 3.7
}
BOOTSTRAP = True

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def encode(card, X):
    """Return (Z, encoders) where Z is float32 design matrix, encoders list of per-feature lookup tables."""
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd).astype(np.float32))
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    return Z, enc

class Node:
    __slots__ = ("feature", "threshold", "left", "right", "value")
    def __init__(self, feature=255, threshold=0, left=-1, right=-1, value=0.0):
        self.feature = feature      # uint8
        self.threshold = threshold  # uint8
        self.left = left            # int32 index in node list
        self.right = right          # int32 index in node list
        self.value = value          # float32 (prob of class 1)

def gini(y):
    if len(y) == 0: return 0.0
    p = y.mean()
    return 2.0 * p * (1.0 - p)

def best_split(X, y, feature_indices, rng):
    best_gini = float("inf")
    best_f = best_t = None
    n, m = X.shape
    for f in feature_indices:
        vals = np.unique(X[:, f])
        if len(vals) <= 1: continue
        # try midpoints between sorted unique values
        for t in (vals[:-1] + vals[1:]) * 0.5:
            mask = X[:, f] <= t
            if mask.sum() == 0 or (~mask).sum() == 0: continue
            g = (mask.sum() * gini(y[mask]) + (~mask).sum() * gini(y[~mask])) / n
            if g < best_gini:
                best_gini, best_f, best_t = g, f, t
    return best_f, best_t, best_gini

def build_tree(X, y, depth, max_depth, min_samples_leaf, max_features, rng, node_list):
    idx = len(node_list)
    node = Node()
    node_list.append(node)  # placeholder
    # stopping criteria
    if depth >= max_depth or len(y) < min_samples_leaf or gini(y) == 0.0:
        node.feature = 255
        node.threshold = 0
        node.left = node.right = -1
        node.value = float(y.mean())
        return idx
    # choose random subset of features
    n_features = X.shape[1]
    feat_idx = rng.choice(n_features, size=min(max_features, n_features), replace=False)
    f, t, _ = best_split(X, y, feat_idx, rng)
    if f is None:
        node.feature = 255
        node.threshold = 0
        node.left = node.right = -1
        node.value = float(y.mean())
        return idx
    node.feature = np.uint8(f)
    node.threshold = np.uint8(np.clip(round(t), 0, 255))
    mask = X[:, f] <= t
    left_idx = build_tree(X[mask], y[mask], depth+1, max_depth, min_samples_leaf, max_features, rng, node_list)
    right_idx = build_tree(X[~mask], y[~mask], depth+1, max_depth, min_samples_leaf, max_features, rng, node_list)
    node.left = left_idx
    node.right = right_idx
    return idx

def train_forest(X, y, n_trees, max_depth, min_samples_leaf, max_features, rng):
    n = X.shape[0]
    trees = []
    for _ in range(n_trees):
        if BOOTSTRAP:
            idx = rng.choice(n, n, replace=True)
        else:
            idx = np.arange(n)
        Xb, yb = X[idx], y[idx]
        node_list = []
        build_tree(Xb, yb, 0, max_depth, min_samples_leaf, max_features, rng, node_list)
        trees.append(node_list)
    return trees

def eval_forest(trees, X):
    n = X.shape[0]
    probs = np.zeros(n, np.float32)
    for tree in trees:
        for i in range(n):
            node = tree[0]
            while node.feature != 255:
                if X[i, node.feature] <= node.threshold:
                    node = tree[node.left]
                else:
                    node = tree[node.right]
            probs[i] += node.value
    probs /= len(trees)
    return (probs > 0.5).astype(np.int64)

def pack_forest(trees, n_features, n_classes, max_depth):
    """Serialize forest to bytes."""
    out = bytearray()
    out += struct.pack("<5I", 0x5246544C, len(trees), n_features, n_classes, max_depth)
    for tree in trees:
        out += struct.pack("<I", len(tree))
        for node in tree:
            # left, right (int32), value (float32), feature, threshold (uint8), pad (uint16)
            out += struct.pack("<iifBBH", node.left, node.right, node.value, node.feature, node.threshold, 0)
    return bytes(out)

def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_raw.shape[0]
    # tuning split: last 20%
    split = int(0.8 * n)
    X_train_raw, y_train = X_raw[:split], y[:split]
    X_tune_raw, y_tune = X_raw[split:], y[split:]
    # encode
    Z_train, enc = encode(card, X_train_raw)
    Z_tune = np.concatenate([E[X_tune_raw[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    # hyperparameter search
    rng = np.random.default_rng(SEED)
    best_acc, best_params, best_trees = -1, None, None
    for n_trees in GRID["n_trees"]:
        for max_depth in GRID["max_depth"]:
            for min_samples_leaf in GRID["min_samples_leaf"]:
                for max_features in GRID["max_features"]:
                    trees = train_forest(Z_train, y_train, n_trees, max_depth, min_samples_leaf, max_features, rng)
                    pred = eval_forest(trees, Z_tune)
                    acc = (pred == y_tune).mean()
                    if acc > best_acc:
                        best_acc, best_params = acc, (n_trees, max_depth, min_samples_leaf, max_features)
                        best_trees = trees
    # retrain on full data with best params
    Z_full, _ = encode(card, X_raw)
    rng = np.random.default_rng(SEED)
    final_trees = train_forest(Z_full, y, *best_params, rng)
    # export
    weights = pack_forest(final_trees, Z_full.shape[1], card["classes"], best_params[1])
    open(sys.argv[4], "wb").write(weights)

if __name__ == "__main__":
    main()
```
```c
/* label-rf inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (d = n_features). Output: 1 byte class (0/1). */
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

typedef struct { int32_t left, right; float value; uint8_t feature, threshold; uint16_t pad; } Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x5246544C) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t n_trees = hd[1], n_features = hd[2], n_classes = hd[3], max_depth = hd[4];
    if (n_classes != 2 || n_features == 0 || n_trees == 0) { fprintf(stderr, "bad header\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    uint32_t offset = 20;
    Node **trees = malloc(n_trees * sizeof(Node *));
    uint32_t *tree_sizes = malloc(n_trees * sizeof(uint32_t));
    for (uint32_t t = 0; t < n_trees; t++) {
        if (offset + 4 > nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        uint32_t n_nodes = *(uint32_t *)(wb + offset); offset += 4;
        if (offset + n_nodes * 16 > nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        trees[t] = (Node *)(wb + offset);
        tree_sizes[t] = n_nodes;
        offset += n_nodes * 16;
    }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != n_features) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, n_features); return 3; }
        float sum = 0.0f;
        for (uint32_t t = 0; t < n_trees; t++) {
            Node *nodes = trees[t];
            uint32_t node_idx = 0;
            while (1) {
                Node *nd = &nodes[node_idx];
                if (nd->feature == 255) { sum += nd->value; break; }
                if (xi[nd->feature] <= nd->threshold) node_idx = nd->left;
                else node_idx = nd->right;
            }
        }
        unsigned char pred = (sum / n_trees > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```