```hypothesis
Family: label-tree (single decision tree with tuned max_depth and min_samples_leaf).
Why: The Adult dataset has mixed ordinal/categorical features; a decision tree captures non-linear interactions and feature thresholds that linear models miss. Trees are extremely fast at inference (few comparisons per sample). Tuning depth/leaf-size on the 20% tuning split should yield a model that beats label-linear (0.8524) while staying well below its CPU cost.
Failure: If dev accuracy ≤ 0.8524 or inference cost exceeds label-linear (≈719 Ir/item), the hypothesis is disproven.
```
```python
"""label-tree: single decision tree for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports weights as: magic(0x54524545), d, n_nodes, C; then flat arrays:
features[n_nodes](uint8), thresholds[n_nodes](uint8),
left[n_nodes](int32), right[n_nodes](int32), leaf_class[n_nodes](uint8).
Internal nodes have left/right >=0; leaves have left=right=-1."""
import json, math, struct, sys

import numpy as np

SEED = 1
TUNE_FRAC = 0.2
MAX_DEPTH_GRID = list(range(1, 11))
MIN_LEAF_GRID = [1, 5, 10, 20]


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


def find_best_split(X, y, indices, min_leaf):
    n = len(indices)
    if n < 2 * min_leaf:
        return None, None, None
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    # class counts in this node
    node_counts = np.bincount(y[indices], minlength=2)
    for feat in range(X.shape[1]):
        vals = X[indices, feat]
        # histogram of class counts per value (0..255)
        hist = np.zeros((256, 2), dtype=np.int32)
        np.add.at(hist, (vals, y[indices]), 1)
        # cumulative from left
        cum = hist.cumsum(axis=0)
        total_left = cum[:-1]          # thresholds 1..255 correspond to cum[0..254]
        total_right = node_counts - total_left
        valid = (total_left[:, 0] + total_left[:, 1] >= min_leaf) & \
                (total_right[:, 0] + total_right[:, 1] >= min_leaf)
        if not np.any(valid):
            continue
        gini_left = 1.0 - np.sum((total_left / (total_left.sum(axis=1, keepdims=True) + 1e-12)) ** 2, axis=1)
        gini_right = 1.0 - np.sum((total_right / (total_right.sum(axis=1, keepdims=True) + 1e-12)) ** 2, axis=1)
        weighted = ( (total_left.sum(axis=1) * gini_left + total_right.sum(axis=1) * gini_right) / n )
        weighted[~valid] = 2.0  # invalidate
        idx = np.argmin(weighted)
        if weighted[idx] < best_gini:
            best_gini = weighted[idx]
            best_feat = feat
            best_thresh = idx + 1  # threshold is value <= thresh go left
    if best_feat == -1:
        return None, None, None
    return best_feat, best_thresh, best_gini


def build_tree(X, y, indices, depth, max_depth, min_leaf, node_arrays):
    # node_arrays: lists for features, thresholds, left, right, leaf_class
    # returns node index
    node_idx = len(node_arrays[0])
    # check stopping criteria
    if depth >= max_depth or len(indices) < 2 * min_leaf:
        # make leaf
        leaf_class = int(np.bincount(y[indices], minlength=2).argmax())
        node_arrays[0].append(0)      # feature (unused)
        node_arrays[1].append(0)      # threshold (unused)
        node_arrays[2].append(-1)     # left
        node_arrays[3].append(-1)     # right
        node_arrays[4].append(leaf_class)
        return node_idx
    feat, thresh, _ = find_best_split(X, y, indices, min_leaf)
    if feat is None:
        leaf_class = int(np.bincount(y[indices], minlength=2).argmax())
        node_arrays[0].append(0)
        node_arrays[1].append(0)
        node_arrays[2].append(-1)
        node_arrays[3].append(-1)
        node_arrays[4].append(leaf_class)
        return node_idx
    # split indices
    vals = X[indices, feat]
    left_mask = vals <= thresh
    left_idx = indices[left_mask]
    right_idx = indices[~left_mask]
    if len(left_idx) < min_leaf or len(right_idx) < min_leaf:
        leaf_class = int(np.bincount(y[indices], minlength=2).argmax())
        node_arrays[0].append(0)
        node_arrays[1].append(0)
        node_arrays[2].append(-1)
        node_arrays[3].append(-1)
        node_arrays[4].append(leaf_class)
        return node_idx
    # internal node: first append placeholder, then build children, then update left/right
    node_arrays[0].append(feat)
    node_arrays[1].append(thresh)
    node_arrays[2].append(-1)  # placeholder
    node_arrays[3].append(-1)
    node_arrays[4].append(0)   # placeholder
    left_child = build_tree(X, y, left_idx, depth + 1, max_depth, min_leaf, node_arrays)
    right_child = build_tree(X, y, right_idx, depth + 1, max_depth, min_leaf, node_arrays)
    node_arrays[2][node_idx] = left_child
    node_arrays[3][node_idx] = right_child
    return node_idx


def predict_tree(X, node_arrays):
    n = X.shape[0]
    preds = np.zeros(n, dtype=np.uint8)
    features = np.array(node_arrays[0], dtype=np.uint8)
    thresholds = np.array(node_arrays[1], dtype=np.uint8)
    left = np.array(node_arrays[2], dtype=np.int32)
    right = np.array(node_arrays[3], dtype=np.int32)
    leaf_class = np.array(node_arrays[4], dtype=np.uint8)
    for i in range(n):
        node = 0
        while left[node] != -1:
            if X[i, features[node]] <= thresholds[node]:
                node = left[node]
            else:
                node = right[node]
        preds[i] = leaf_class[node]
    return preds


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    n = X.shape[0]
    d = card["input"]["bytes"]
    C = card["classes"]
    # tuning split: last 20% in file order
    tune_start = int(n * (1 - TUNE_FRAC))
    train_idx = np.arange(tune_start)
    tune_idx = np.arange(tune_start, n)

    best_acc = -1.0
    best_params = None
    best_node_arrays = None

    for max_depth in MAX_DEPTH_GRID:
        for min_leaf in MIN_LEAF_GRID:
            node_arrays = [[], [], [], [], []]  # features, thresholds, left, right, leaf_class
            build_tree(X, y, train_idx, 0, max_depth, min_leaf, node_arrays)
            preds = predict_tree(X[tune_idx], node_arrays)
            acc = (preds == y[tune_idx]).mean()
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_leaf)
                best_node_arrays = node_arrays

    # retrain on full data with best params
    max_depth, min_leaf = best_params
    node_arrays = [[], [], [], [], []]
    build_tree(X, y, np.arange(n), 0, max_depth, min_leaf, node_arrays)

    # write weights
    magic = 0x54524545  # "TREE"
    n_nodes = len(node_arrays[0])
    features = np.array(node_arrays[0], dtype=np.uint8)
    thresholds = np.array(node_arrays[1], dtype=np.uint8)
    left = np.array(node_arrays[2], dtype=np.int32)
    right = np.array(node_arrays[3], dtype=np.int32)
    leaf_class = np.array(node_arrays[4], dtype=np.uint8)

    header = struct.pack("<IIII", magic, d, n_nodes, C)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(features.tobytes())
        f.write(thresholds.tobytes())
        f.write(left.tobytes())
        f.write(right.tobytes())
        f.write(leaf_class.tobytes())


if __name__ == "__main__":
    main()
```
```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output record: 1 byte class index. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | (uint32_t)wb[3]<<24;
    if (magic != 0x54524545) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t d = wb[4] | wb[5]<<8 | wb[6]<<16 | (uint32_t)wb[7]<<24;
    uint32_t n_nodes = wb[8] | wb[9]<<8 | wb[10]<<16 | (uint32_t)wb[11]<<24;
    uint32_t C = wb[12] | wb[13]<<8 | wb[14]<<16 | (uint32_t)wb[15]<<24;
    if (C != 2 || d != 14) { fprintf(stderr, "unexpected d or C\n"); return 3; }
    size_t expected = 16 + n_nodes * (1 + 1 + 4 + 4 + 1);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const uint8_t *features = wb + 16;
    const uint8_t *thresholds = features + n_nodes;
    const int32_t *left = (const int32_t *)(thresholds + n_nodes);
    const int32_t *right = left + n_nodes;
    const uint8_t *leaf_class = (const uint8_t *)(right + n_nodes);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        int node = 0;
        while (left[node] != -1) {
            if (xi[features[node]] <= thresholds[node])
                node = left[node];
            else
                node = right[node];
        }
        unsigned char out = leaf_class[node];
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```