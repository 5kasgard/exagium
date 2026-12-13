```hypothesis
Family: label-rf (small deterministic random forest).  
Reason: Adult has mixed ordinal/categorical features already quantized to 0-255; a shallow forest (10 trees, depth 5) with bootstrap sampling and random feature subsets captures non-linear interactions that linear models miss, while inference is just a few integer comparisons per tree — far cheaper than MLP or GBDT.  
Failure signal: if dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds label-linear (719 Ir/item).
```

```python
"""label-rf: small deterministic random forest for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Trains on full train.in after choosing hyperparameters on last 20% (tuning split).
Exports: magic 0x52464C31, n_trees, max_depth, n_features, n_classes; per tree: n_nodes, then nodes (feature, threshold, left, right, leaf_class)."""
import json, math, struct, sys
import numpy as np

SEED = 1
# Hyperparameter grid for tuning split
N_TREES_GRID = [5, 10, 20]
MAX_DEPTH_GRID = [3, 4, 5, 6]
MIN_SAMPLES_LEAF_GRID = [10, 20, 50]
MAX_FEATURES_GRID = [3, 4, 5]  # sqrt(14) ≈ 3.7


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def gini(counts):
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    return 1.0 - np.sum(p * p)


def build_tree(X, y, depth, max_depth, min_samples_leaf, max_features, rng):
    n_samples = X.shape[0]
    if n_samples < min_samples_leaf or depth == max_depth:
        return None, np.bincount(y, minlength=2).argmax()
    # Random feature subset
    features = rng.choice(X.shape[1], size=max_features, replace=False)
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    for feat in features:
        # Histogram of class counts per bin (0-255)
        hist = np.zeros((256, 2), dtype=np.int32)
        np.add.at(hist, (X[:, feat], y), 1)
        total_counts = hist.sum(axis=0)
        left_counts = np.zeros(2, dtype=np.int32)
        for thresh in range(255):  # split at <= thresh vs > thresh
            left_counts += hist[thresh]
            right_counts = total_counts - left_counts
            n_left = left_counts.sum()
            n_right = right_counts.sum()
            if n_left == 0 or n_right == 0:
                continue
            g = (n_left * gini(left_counts) + n_right * gini(right_counts)) / n_samples
            if g < best_gini:
                best_gini = g
                best_feat = feat
                best_thresh = thresh
    if best_feat == -1:
        return None, np.bincount(y, minlength=2).argmax()
    # Split
    mask = X[:, best_feat] <= best_thresh
    left_idx = np.where(mask)[0]
    right_idx = np.where(~mask)[0]
    if len(left_idx) == 0 or len(right_idx) == 0:
        return None, np.bincount(y, minlength=2).argmax()
    left_node = build_tree(X[left_idx], y[left_idx], depth + 1, max_depth, min_samples_leaf, max_features, rng)
    right_node = build_tree(X[right_idx], y[right_idx], depth + 1, max_depth, min_samples_leaf, max_features, rng)
    return (best_feat, best_thresh, left_node, right_node), None


def flatten_tree(node, nodes_list):
    """Convert recursive tree to flat list of nodes (feat, thresh, left, right, leaf_class).
    Returns index of root in nodes_list."""
    if node[1] is not None:  # leaf
        leaf_class = node[1]
        idx = len(nodes_list)
        nodes_list.append((-1, -1, -1, -1, leaf_class))
        return idx
    feat, thresh, left_node, right_node = node[0]
    left_idx = flatten_tree(left_node, nodes_list)
    right_idx = flatten_tree(right_node, nodes_list)
    idx = len(nodes_list)
    nodes_list.append((feat, thresh, left_idx, right_idx, -1))
    return idx


def predict_tree(nodes, root_idx, x):
    idx = root_idx
    while True:
        feat, thresh, left, right, leaf = nodes[idx]
        if feat == -1:
            return leaf
        if x[feat] <= thresh:
            idx = left
        else:
            idx = right


def evaluate_forest(trees, roots, X):
    n = X.shape[0]
    votes = np.zeros(n, dtype=np.int32)
    for nodes, root in zip(trees, roots):
        for i in range(n):
            votes[i] += predict_tree(nodes, root, X[i])
    return (votes > len(trees) // 2).astype(np.int64)


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_total = X_all.shape[0]
    n_tune = int(0.2 * n_total)
    # Tuning split: last 20% in file order
    X_train, X_tune = X_all[:-n_tune], X_all[-n_tune:]
    y_train, y_tune = y_all[:-n_tune], y_all[-n_tune:]

    best_acc = -1.0
    best_params = None
    base_rng = np.random.default_rng(SEED)

    for n_trees in N_TREES_GRID:
        for max_depth in MAX_DEPTH_GRID:
            for min_samples_leaf in MIN_SAMPLES_LEAF_GRID:
                for max_features in MAX_FEATURES_GRID:
                    # Train on 80% with fixed seeds per tree
                    trees = []
                    roots = []
                    for t in range(n_trees):
                        rng = np.random.default_rng(SEED + t * 1000)
                        # Bootstrap sample
                        idx = rng.integers(0, len(X_train), len(X_train))
                        X_bs, y_bs = X_train[idx], y_train[idx]
                        tree, _ = build_tree(X_bs, y_bs, 0, max_depth, min_samples_leaf, max_features, rng)
                        nodes = []
                        root = flatten_tree(tree, nodes)
                        trees.append(nodes)
                        roots.append(root)
                    pred = evaluate_forest(trees, roots, X_tune)
                    acc = (pred == y_tune).mean()
                    if acc > best_acc:
                        best_acc = acc
                        best_params = (n_trees, max_depth, min_samples_leaf, max_features)

    # Retrain on full data with best params
    n_trees, max_depth, min_samples_leaf, max_features = best_params
    trees = []
    roots = []
    for t in range(n_trees):
        rng = np.random.default_rng(SEED + t * 1000)
        idx = rng.integers(0, n_total, n_total)
        X_bs, y_bs = X_all[idx], y_all[idx]
        tree, _ = build_tree(X_bs, y_bs, 0, max_depth, min_samples_leaf, max_features, rng)
        nodes = []
        root = flatten_tree(tree, nodes)
        trees.append(nodes)
        roots.append(root)

    # Write weights.bin
    # Magic, n_trees, max_depth, n_features, n_classes
    out = struct.pack("<5i", 0x52464C31, n_trees, max_depth, X_all.shape[1], 2)
    for nodes, root in zip(trees, roots):
        out += struct.pack("<2i", len(nodes), root)
        for feat, thresh, left, right, leaf in nodes:
            out += struct.pack("<5i", feat, thresh, left, right, leaf)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rf inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (raw features). Output: 1 byte class (0 or 1). */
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

typedef struct { int32_t feat, thresh, left, right, leaf; } Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x52464C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_trees = hd[1], max_depth = hd[2], n_features = hd[3], n_classes = hd[4];
    if (n_features != 14 || n_classes != 2 || n_trees <= 0 || max_depth <= 0) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    int32_t *p = hd + 5;
    long bytes_left = nw - 20;
    Node **trees = malloc(n_trees * sizeof(Node*));
    int32_t *roots = malloc(n_trees * sizeof(int32_t));
    for (int t = 0; t < n_trees; t++) {
        if (bytes_left < 8) { fprintf(stderr, "truncated weights\n"); return 3; }
        int32_t n_nodes = p[0], root = p[1];
        p += 2; bytes_left -= 8;
        if (bytes_left < (long)n_nodes * 20) { fprintf(stderr, "truncated weights\n"); return 3; }
        trees[t] = (Node*)p;
        roots[t] = root;
        p += n_nodes * 5;
        bytes_left -= n_nodes * 20;
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)n_features) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, n_features); return 3; }
        int votes = 0;
        for (int t = 0; t < n_trees; t++) {
            int idx = roots[t];
            while (1) {
                Node nd = trees[t][idx];
                if (nd.feat == -1) { votes += nd.leaf; break; }
                if (xi[nd.feat] <= nd.thresh) idx = nd.left;
                else idx = nd.right;
            }
        }
        out_byte = (votes > n_trees / 2) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```