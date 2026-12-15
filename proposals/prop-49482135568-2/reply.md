```hypothesis
Family: label-dtree (single CART decision tree with target-based ordinal encoding for categorical features).
Why it should beat label-linear: Adult has mixed ordinal/categorical features and non-linear interactions (e.g., education×occupation). A single tree captures such interactions natively while staying extremely fast at inference (only a few integer comparisons per sample). By mapping each categorical feature to an ordinal rank based on target mean (à la LightGBM), we keep the model compact and splits simple.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or inference cost (Ir/item) exceeds label-linear by >2×, the hypothesis does not hold.
```

```python
"""label-dtree: single decision tree for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Encodes categorical features by target-mean rank, then learns a CART tree with Gini splits.
Exports: magic 0x44545245, d, C, max_depth, num_categorical, num_nodes,
         cat_flags[d], cat_maps[num_categorical][256],
         nodes[num_nodes] (each 16 bytes: type,feature,threshold,class,left,right)."""
import json, math, struct, sys

import numpy as np

SEED = 1
MIN_SAMPLES_LEAF = 10
MAX_DEPTH_CANDIDATES = [5, 10, 15, 20, 25, 30]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini_impurity(counts):
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    return 1.0 - np.sum(p * p)

def build_tree(X, y, indices, depth, max_depth, nodes, cat_flags):
    """Returns node index of the root of this subtree."""
    n = len(indices)
    if n == 0:
        # Should not happen with proper splits
        leaf_class = 0
        nodes.append((1, 0, 0, leaf_class, 0, 0))
        return len(nodes) - 1

    # Class distribution
    classes = y[indices]
    counts = np.bincount(classes, minlength=2)
    # Leaf conditions
    if depth >= max_depth or n < MIN_SAMPLES_LEAF or counts[0] == 0 or counts[1] == 0:
        leaf_class = 0 if counts[0] >= counts[1] else 1
        nodes.append((1, 0, 0, leaf_class, 0, 0))
        return len(nodes) - 1

    parent_gini = gini_impurity(counts)
    best_gain = -1.0
    best_feat = -1
    best_thresh = -1
    best_left_idx = None
    best_right_idx = None

    # Try each feature
    for feat in range(X.shape[1]):
        # Histogram of class counts per value (0..255)
        hist = np.zeros((256, 2), dtype=np.int32)
        for idx in indices:
            val = X[idx, feat]
            cls = y[idx]
            hist[val, cls] += 1
        # Cumulative sums from left to right
        cum = np.cumsum(hist, axis=0)
        total_left = cum[:-1]          # thresholds 0..254
        total_right = cum[-1] - total_left
        left_counts = total_left.sum(axis=1)
        right_counts = total_right.sum(axis=1)
        # Avoid empty splits
        valid = (left_counts > 0) & (right_counts > 0)
        if not np.any(valid):
            continue
        left_gini = np.zeros(255)
        right_gini = np.zeros(255)
        for c in range(2):
            left_gini += (total_left[:, c] / left_counts) ** 2
            right_gini += (total_right[:, c] / right_counts) ** 2
        left_gini = 1 - left_gini
        right_gini = 1 - right_gini
        weighted_gini = (left_counts * left_gini + right_counts * right_gini) / n
        gain = parent_gini - weighted_gini
        # Find best threshold for this feature
        # We want max gain; tie-break by smallest threshold
        valid_gains = np.where(valid, gain, -1)
        local_best_idx = np.argmax(valid_gains)
        local_best_gain = valid_gains[local_best_idx]
        if local_best_gain > best_gain + 1e-12 or (abs(local_best_gain - best_gain) < 1e-12 and (best_feat == -1 or feat < best_feat or (feat == best_feat and local_best_idx < best_thresh))):
            best_gain = local_best_gain
            best_feat = feat
            best_thresh = local_best_idx

    if best_gain <= 1e-12:
        # No useful split
        leaf_class = 0 if counts[0] >= counts[1] else 1
        nodes.append((1, 0, 0, leaf_class, 0, 0))
        return len(nodes) - 1

    # Split indices
    left_mask = X[indices, best_feat] <= best_thresh
    left_indices = indices[left_mask]
    right_indices = indices[~left_mask]

    # Create internal node (placeholder, will fill children after recursion)
    node_idx = len(nodes)
    nodes.append((0, best_feat, best_thresh, 0, 0, 0))  # type=0 internal

    left_child = build_tree(X, y, left_indices, depth + 1, max_depth, nodes, cat_flags)
    right_child = build_tree(X, y, right_indices, depth + 1, max_depth, nodes, cat_flags)

    # Update node with children
    nodes[node_idx] = (0, best_feat, best_thresh, 0, left_child, right_child)
    return node_idx

def evaluate_tree(nodes, X, y, indices, cat_flags, cat_maps):
    correct = 0
    for idx in indices:
        x = X[idx]
        # Transform categorical features on the fly
        x_trans = x.copy()
        for j, flag in enumerate(cat_flags):
            if flag:
                x_trans[j] = cat_maps[j][x[j]]
        node_idx = 0
        while True:
            node = nodes[node_idx]
            if node[0] == 1:  # leaf
                pred = node[3]
                break
            feat, thresh, left, right = node[1], node[2], node[4], node[5]
            if x_trans[feat] <= thresh:
                node_idx = left
            else:
                node_idx = right
        if pred == y[idx]:
            correct += 1
    return correct / len(indices)

def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    d = card["input"]["bytes"]
    C = card["classes"]
    types = card["input"]["types"]

    # Categorical flags and target-mean rank maps
    cat_flags = [1 if t == "categorical" else 0 for t in types]
    cat_maps = []
    for j, flag in enumerate(cat_flags):
        if flag:
            means = np.zeros(256, dtype=np.float64)
            global_mean = y.mean()
            for val in range(256):
                mask = (X_raw[:, j] == val)
                if np.any(mask):
                    means[val] = y[mask].mean()
                else:
                    means[val] = global_mean
            # Sort categories by mean, break ties by category value
            order = np.argsort(means, kind='stable')
            rank = np.zeros(256, dtype=np.uint8)
            for r, cat in enumerate(order):
                rank[cat] = r
            cat_maps.append(rank)
        else:
            cat_maps.append(None)

    # Transform all data once
    X = X_raw.copy()
    for j, flag in enumerate(cat_flags):
        if flag:
            X[:, j] = cat_maps[j][X_raw[:, j]]

    N = len(y)
    split_idx = int(0.8 * N)
    train_idx = np.arange(split_idx)
    valid_idx = np.arange(split_idx, N)

    best_depth = MAX_DEPTH_CANDIDATES[0]
    best_acc = -1.0
    for depth in MAX_DEPTH_CANDIDATES:
        nodes = []
        build_tree(X, y, train_idx, 0, depth, nodes, cat_flags)
        acc = evaluate_tree(nodes, X, y, valid_idx, cat_flags, cat_maps)
        if acc > best_acc + 1e-12:
            best_acc = acc
            best_depth = depth

    # Retrain on full data
    nodes = []
    build_tree(X, y, np.arange(N), 0, best_depth, nodes, cat_flags)
    num_nodes = len(nodes)
    num_categorical = sum(cat_flags)

    # Write weights.bin
    magic = 0x44545245  # "ERDT"
    with open(sys.argv[4], "wb") as f:
        # Header: magic, d, C, max_depth, num_categorical, num_nodes
        f.write(struct.pack("<IBBBBI", magic, d, C, best_depth, num_categorical, num_nodes))
        # Categorical flags (d bytes)
        f.write(bytes(cat_flags))
        # Categorical maps (num_categorical * 256 bytes)
        for j, flag in enumerate(cat_flags):
            if flag:
                f.write(cat_maps[j].tobytes())
        # Nodes (each 16 bytes: type,feature,threshold,class,left,right)
        for node in nodes:
            f.write(struct.pack("<BBBBII", *node))

if __name__ == "__main__":
    main()
```

```c
/* label-dtree inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte class (0 or 1). */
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
    uint8_t type;      // 1=leaf, 0=internal
    uint8_t feature;
    uint8_t threshold;
    uint8_t class_;    // valid for leaf
    uint32_t left;
    uint32_t right;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    unsigned char *p = w;

    if (nw < 12) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = *(uint32_t*)p; p += 4;
    if (magic != 0x44545245) { fprintf(stderr, "bad magic\n"); return 3; }
    uint8_t d = *p++; if (d != 14) { fprintf(stderr, "bad d\n"); return 3; }
    uint8_t C = *p++; if (C != 2) { fprintf(stderr, "bad C\n"); return 3; }
    uint8_t max_depth = *p++;
    uint8_t num_categorical = *p++;
    uint32_t num_nodes = *(uint32_t*)p; p += 4;

    uint8_t cat_flags[14];
    memcpy(cat_flags, p, d); p += d;

    uint8_t *cat_map[14] = {0};
    for (int j = 0; j < d; j++) {
        if (cat_flags[j]) {
            cat_map[j] = p;
            p += 256;
        }
    }

    Node *nodes = malloc(num_nodes * sizeof(Node));
    for (uint32_t i = 0; i < num_nodes; i++) {
        if (p + 16 > w + nw) { fprintf(stderr, "truncated nodes\n"); return 3; }
        nodes[i].type = p[0];
        nodes[i].feature = p[1];
        nodes[i].threshold = p[2];
        nodes[i].class_ = p[3];
        nodes[i].left = *(uint32_t*)(p + 4);
        nodes[i].right = *(uint32_t*)(p + 8);
        p += 16;
    }
    if (p != w + nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    uint8_t x_trans[14];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            if (cat_flags[j]) x_trans[j] = cat_map[j][xi[j]];
            else x_trans[j] = xi[j];
        }
        uint32_t node_idx = 0;
        while (1) {
            Node nd = nodes[node_idx];
            if (nd.type) { put_rec(stdout, &nd.class_, 1); break; }
            if (x_trans[nd.feature] <= nd.threshold) node_idx = nd.left;
            else node_idx = nd.right;
        }
    }
    return 0;
}
```