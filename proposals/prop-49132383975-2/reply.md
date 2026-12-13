```hypothesis
Family: label-tree (single CART decision tree with target encoding for categorical features).
Why: Adult has mixed ordinal/categorical features; target encoding gives categorical variables a meaningful order for axis-aligned splits. A depth-tuned tree captures non-linear interactions that linear models miss, while inference stays ultra-fast (a few table lookups and comparisons). The tuning split chooses max depth (1–10) to avoid overfitting.
Failure signal: If dev accuracy ≤ label-linear (0.8524) the task is essentially linear or the encoding hurts; if instructions/item exceed ~2000 the tree is too deep for the cost target.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
MIN_SAMPLES_SPLIT = 10
MAX_DEPTH_CANDIDATES = range(1, 11)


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
    p = y.mean()
    return 2.0 * p * (1.0 - p)


def best_split(X, y, feature_indices):
    n, d = X.shape
    best_gini = float('inf')
    best_feat = -1
    best_thresh = -1
    for feat in feature_indices:
        vals = X[:, feat]
        for thresh in range(255):
            left = vals <= thresh
            right = ~left
            n_left = left.sum()
            n_right = right.sum()
            if n_left < MIN_SAMPLES_SPLIT or n_right < MIN_SAMPLES_SPLIT:
                continue
            gini_left = gini(y[left])
            gini_right = gini(y[right])
            weighted = (n_left * gini_left + n_right * gini_right) / n
            if weighted < best_gini:
                best_gini = weighted
                best_feat = feat
                best_thresh = thresh
    return best_feat, best_thresh, best_gini


def build_tree(X, y, max_depth, depth=0):
    if depth == max_depth or len(np.unique(y)) == 1 or len(y) < MIN_SAMPLES_SPLIT:
        cls = 1 if y.mean() >= 0.5 else 0
        return {'leaf': True, 'class': cls}
    feat, thresh, _ = best_split(X, y, list(range(X.shape[1])))
    if feat == -1:
        cls = 1 if y.mean() >= 0.5 else 0
        return {'leaf': True, 'class': cls}
    left_mask = X[:, feat] <= thresh
    right_mask = ~left_mask
    left = build_tree(X[left_mask], y[left_mask], max_depth, depth + 1)
    right = build_tree(X[right_mask], y[right_mask], max_depth, depth + 1)
    return {'leaf': False, 'feature': feat, 'threshold': thresh, 'left': left, 'right': right}


def tree_to_arrays(tree, nodes_list):
    if tree['leaf']:
        idx = len(nodes_list)
        nodes_list.append((-1, 0, -1, -1, tree['class']))
        return idx
    else:
        left_idx = tree_to_arrays(tree['left'], nodes_list)
        right_idx = tree_to_arrays(tree['right'], nodes_list)
        idx = len(nodes_list)
        nodes_list.append((tree['feature'], tree['threshold'], left_idx, right_idx, -1))
        return idx


def compute_mappings(X, y, cat_features):
    d = X.shape[1]
    mappings = np.zeros((d, 256), dtype=np.uint8)
    for j in range(d):
        if j in cat_features:
            means = np.zeros(256, dtype=np.float32)
            for v in range(256):
                mask = X[:, j] == v
                means[v] = y[mask].mean() if mask.any() else y.mean()
            order = np.argsort(means, kind='stable')
            rank = np.zeros(256, dtype=np.uint8)
            for r, v in enumerate(order):
                rank[v] = r
            mappings[j] = rank
        else:
            mappings[j] = np.arange(256, dtype=np.uint8)
    return mappings


def apply_mappings(X, mappings):
    return mappings[np.arange(X.shape[1]), X.T].T


def evaluate(tree, X, y):
    n = X.shape[0]
    preds = np.zeros(n, dtype=np.int64)
    for i in range(n):
        node = tree
        while not node['leaf']:
            if X[i, node['feature']] <= node['threshold']:
                node = node['left']
            else:
                node = node['right']
        preds[i] = node['class']
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    cat_features = [i for i, t in enumerate(types) if t == "categorical"]

    n = X.shape[0]
    split_idx = int(n * 0.8)
    X_train, X_tune = X[:split_idx], X[split_idx:]
    y_train, y_tune = y[:split_idx], y[split_idx:]

    best_depth = 1
    best_acc = -1.0
    for depth in MAX_DEPTH_CANDIDATES:
        mappings = compute_mappings(X_train, y_train, cat_features)
        X_train_mapped = apply_mappings(X_train, mappings)
        tree = build_tree(X_train_mapped, y_train, max_depth=depth)
        X_tune_mapped = apply_mappings(X_tune, mappings)
        acc = evaluate(tree, X_tune_mapped, y_tune)
        if acc > best_acc:
            best_acc = acc
            best_depth = depth

    mappings = compute_mappings(X, y, cat_features)
    X_mapped = apply_mappings(X, mappings)
    tree = build_tree(X_mapped, y, max_depth=best_depth)
    nodes = []
    root_idx = tree_to_arrays(tree, nodes)
    num_nodes = len(nodes)

    magic = 0x54524545  # "TREE"
    out = struct.pack("<4I", magic, d, num_nodes, root_idx)
    out += mappings.astype(np.uint8).tobytes()
    for node in nodes:
        out += struct.pack("<5i", *node)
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *weights = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)weights;
    if (hd[0] != 0x54524545) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1];
    int num_nodes = hd[2];
    int root_idx = hd[3];
    long mapping_bytes = (long)d * 256;
    long nodes_bytes = (long)num_nodes * 5 * 4;
    if (nw != 16 + mapping_bytes + nodes_bytes) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    unsigned char *mapping = weights + 16;
    int32_t *nodes = (int32_t *)(weights + 16 + mapping_bytes);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        unsigned char mapped[14];
        for (int j = 0; j < d; j++) {
            mapped[j] = mapping[(long)j * 256 + xi[j]];
        }
        int node_idx = root_idx;
        while (1) {
            int32_t feature = nodes[(long)node_idx * 5 + 0];
            if (feature == -1) {
                int32_t leaf_class = nodes[(long)node_idx * 5 + 4];
                unsigned char best = (unsigned char)leaf_class;
                put_rec(stdout, &best, 1);
                break;
            }
            int32_t threshold = nodes[(long)node_idx * 5 + 1];
            int32_t left = nodes[(long)node_idx * 5 + 2];
            int32_t right = nodes[(long)node_idx * 5 + 3];
            if (mapped[feature] <= threshold) {
                node_idx = left;
            } else {
                node_idx = right;
            }
        }
    }
    return 0;
}
```