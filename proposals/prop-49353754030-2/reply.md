```hypothesis
Family: label-tree (single decision tree, depth ≤ 5). The Adult task has 14 byte-wise features (quantized ordinal, categorical indices). A shallow tree can capture non-linear interactions (e.g., education × occupation) that linear models miss, while staying extremely fast and small. We tune max_depth on the last 20% of train.in, then train on all data. Failure mode: if depth 5 still underfits (dev accuracy ≤ 0.8524) or overfits (dev accuracy drops vs. validation), the family is not competitive.
```
```python
"""label-tree: single decision tree for tabular byte features.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports weights.bin: magic 0x54524545, d, C, max_depth, n_nodes, then n_nodes * (feature, threshold, left, right) int32.
Leaf nodes have feature=-1, threshold=class (0/1)."""
import json, math, struct, sys

import numpy as np

SEED = 1
VAL_FRACTION = 0.2
CANDIDATE_DEPTHS = [3, 4, 5, 6]  # will choose on validation split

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

def best_split(X, y, feature_idx):
    """Return (threshold, gini_gain) for best split on feature_idx, or (None, 0) if no gain."""
    vals = X[:, feature_idx]
    # Only consider thresholds that actually separate values present in this node
    uniq = np.unique(vals)
    if len(uniq) <= 1:
        return None, 0.0
    # Try midpoints between consecutive unique values
    best_gain = 0.0
    best_thr = None
    parent_gini = gini(y)
    n = len(y)
    for i in range(len(uniq) - 1):
        thr = (uniq[i] + uniq[i + 1]) // 2  # integer threshold
        left = vals <= thr
        right = ~left
        if left.sum() == 0 or right.sum() == 0:
            continue
        gain = parent_gini - (left.sum() * gini(y[left]) + right.sum() * gini(y[right])) / n
        if gain > best_gain + 1e-12:
            best_gain = gain
            best_thr = thr
    return best_thr, best_gain

def build_tree(X, y, max_depth, depth=0, node_list=None):
    """Recursively build tree, appending nodes to node_list. Returns index of root node."""
    if node_list is None:
        node_list = []
    # Stopping criteria
    if depth >= max_depth or len(np.unique(y)) == 1 or len(y) < 10:
        # Leaf
        # Majority class (ties: smaller class index)
        vals, counts = np.unique(y, return_counts=True)
        leaf_class = vals[np.argmax(counts)]
        node_list.append((-1, int(leaf_class), -1, -1))
        return len(node_list) - 1
    # Find best feature and threshold
    best_feat = -1
    best_thr = None
    best_gain = 0.0
    for f in range(X.shape[1]):
        thr, gain = best_split(X, y, f)
        if gain > best_gain:
            best_gain = gain
            best_feat = f
            best_thr = thr
    if best_feat == -1 or best_thr is None or best_gain <= 1e-12:
        # No useful split
        vals, counts = np.unique(y, return_counts=True)
        leaf_class = vals[np.argmax(counts)]
        node_list.append((-1, int(leaf_class), -1, -1))
        return len(node_list) - 1
    # Split
    left_mask = X[:, best_feat] <= best_thr
    right_mask = ~left_mask
    # Create internal node placeholder (children will be filled after recursion)
    node_idx = len(node_list)
    node_list.append((best_feat, int(best_thr), -1, -1))
    left_idx = build_tree(X[left_mask], y[left_mask], max_depth, depth + 1, node_list)
    right_idx = build_tree(X[right_mask], y[right_mask], max_depth, depth + 1, node_list)
    # Update children indices
    node_list[node_idx] = (best_feat, int(best_thr), left_idx, right_idx)
    return node_idx

def evaluate_tree(X, y, nodes):
    """Return accuracy of tree on (X, y)."""
    n = len(y)
    pred = np.zeros(n, dtype=np.int64)
    for i in range(n):
        node_idx = 0
        while True:
            feat, thr, left, right = nodes[node_idx]
            if feat == -1:
                pred[i] = thr
                break
            if X[i, feat] <= thr:
                node_idx = left
            else:
                node_idx = right
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    n = len(y)
    # Split last 20% for validation (file order)
    val_start = int(n * (1 - VAL_FRACTION))
    X_train, y_train = X[:val_start], y[:val_start]
    X_val, y_val = X[val_start:], y[val_start:]
    # Tune max_depth on validation
    best_depth = CANDIDATE_DEPTHS[0]
    best_val_acc = -1.0
    for depth in CANDIDATE_DEPTHS:
        nodes = []
        build_tree(X_train, y_train, depth, node_list=nodes)
        acc = evaluate_tree(X_val, y_val, nodes)
        if acc > best_val_acc:
            best_val_acc = acc
            best_depth = depth
    # Train on full data with best depth
    nodes = []
    build_tree(X, y, best_depth, node_list=nodes)
    # Write weights.bin
    # Magic, d, C, max_depth, n_nodes
    magic = 0x54524545  # "TREE"
    n_nodes = len(nodes)
    hdr = struct.pack("<5i", magic, d, C, best_depth, n_nodes)
    node_data = b""
    for feat, thr, left, right in nodes:
        node_data += struct.pack("<4i", feat, thr, left, right)
    open(sys.argv[4], "wb").write(hdr + node_data)

if __name__ == "__main__":
    main()
```
```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: one byte class per record. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x54524545) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], max_depth = hd[3], n_nodes = hd[4];
    if (d <= 0 || C != 2 || max_depth <= 0 || n_nodes <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 20L + 16L * n_nodes;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    /* nodes: feature, threshold, left, right (int32 each) */
    int32_t *nodes = hd + 5;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int node_idx = 0;
        while (1) {
            int32_t feat = nodes[node_idx * 4 + 0];
            int32_t thr  = nodes[node_idx * 4 + 1];
            int32_t left = nodes[node_idx * 4 + 2];
            int32_t right = nodes[node_idx * 4 + 3];
            if (feat == -1) {
                unsigned char cls = (unsigned char)thr;
                put_rec(stdout, &cls, 1);
                break;
            }
            if (xi[feat] <= (unsigned char)thr)
                node_idx = left;
            else
                node_idx = right;
        }
    }
    return 0;
}
```