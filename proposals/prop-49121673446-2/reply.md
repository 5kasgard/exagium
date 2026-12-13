```hypothesis
We propose a decision tree family (label-dt) that learns a single binary decision tree with greedy Gini splits, treating all 14 features as ordinal (0–255). It should capture feature interactions that linear models miss, potentially beating label-linear accuracy while maintaining very fast inference (only a few comparisons per sample). If it does not beat label-linear on dev accuracy, or if its inference cost exceeds label-linear, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
# Hyperparameter grid for tuning on the last 20% of train.in (file order)
MAX_DEPTH_GRID = [3, 4, 5, 6, 7, 8, 9, 10]
MIN_LEAF_GRID = [1, 5, 10, 20, 50]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def gini_impurity(counts):
    # counts: [n0, n1]
    total = counts[0] + counts[1]
    if total == 0:
        return 0.0
    p0 = counts[0] / total
    p1 = counts[1] / total
    return 1.0 - p0 * p0 - p1 * p1


def build_tree(X, y, indices, depth, max_depth, min_leaf, node_arrays):
    """
    Recursively build tree. node_arrays is a dict of lists that will be filled.
    Returns node index.
    """
    n = len(indices)
    if n == 0:
        # Should not happen, but make a leaf with majority 0
        node_arrays['feature'].append(-1)
        node_arrays['threshold'].append(0.0)
        node_arrays['left'].append(-1)
        node_arrays['right'].append(-1)
        node_arrays['leaf_value'].append(0)
        return len(node_arrays['feature']) - 1

    # Class counts
    classes = y[indices]
    n0 = np.count_nonzero(classes == 0)
    n1 = n - n0
    total_counts = np.array([n0, n1], dtype=np.int64)

    # Stopping conditions
    if depth >= max_depth or n0 == 0 or n1 == 0 or n < 2 * min_leaf:
        # Leaf: majority class (0 if tie)
        leaf_val = 0 if n0 >= n1 else 1
        node_arrays['feature'].append(-1)
        node_arrays['threshold'].append(0.0)
        node_arrays['left'].append(-1)
        node_arrays['right'].append(-1)
        node_arrays['leaf_value'].append(leaf_val)
        return len(node_arrays['feature']) - 1

    best_gini = float('inf')
    best_feature = -1
    best_threshold = -1
    best_left_counts = None
    best_right_counts = None

    # For each feature, compute histograms of class counts per value (0..255)
    for feat in range(X.shape[1]):
        vals = X[indices, feat]
        # Histogram: 256 bins, 2 classes
        hist = np.zeros((256, 2), dtype=np.int64)
        np.add.at(hist, (vals, classes), 1)

        # Cumulative sums from left to right
        cum = hist.cumsum(axis=0)
        total = cum[-1]  # [n0, n1]

        # Try thresholds 0..254 (split <= t vs > t)
        for t in range(255):
            left_counts = cum[t]
            right_counts = total - left_counts
            if left_counts.sum() < min_leaf or right_counts.sum() < min_leaf:
                continue
            # Weighted Gini
            w_left = left_counts.sum()
            w_right = right_counts.sum()
            gini = (w_left * gini_impurity(left_counts) + w_right * gini_impurity(right_counts)) / n
            if gini < best_gini:
                best_gini = gini
                best_feature = feat
                best_threshold = t
                best_left_counts = left_counts
                best_right_counts = right_counts

    if best_feature == -1:
        # No valid split found
        leaf_val = 0 if n0 >= n1 else 1
        node_arrays['feature'].append(-1)
        node_arrays['threshold'].append(0.0)
        node_arrays['left'].append(-1)
        node_arrays['right'].append(-1)
        node_arrays['leaf_value'].append(leaf_val)
        return len(node_arrays['feature']) - 1

    # Split indices
    left_mask = X[indices, best_feature] <= best_threshold
    left_indices = indices[left_mask]
    right_indices = indices[~left_mask]

    # Create internal node (placeholder, will fill children after recursion)
    node_idx = len(node_arrays['feature'])
    node_arrays['feature'].append(best_feature)
    node_arrays['threshold'].append(float(best_threshold))
    node_arrays['left'].append(-1)   # temporary
    node_arrays['right'].append(-1)
    node_arrays['leaf_value'].append(-1)  # -1 indicates internal

    # Recurse
    left_child = build_tree(X, y, left_indices, depth + 1, max_depth, min_leaf, node_arrays)
    right_child = build_tree(X, y, right_indices, depth + 1, max_depth, min_leaf, node_arrays)

    # Update children
    node_arrays['left'][node_idx] = left_child
    node_arrays['right'][node_idx] = right_child

    return node_idx


def train_and_eval(X, y, train_idx, val_idx, max_depth, min_leaf):
    node_arrays = {'feature': [], 'threshold': [], 'left': [], 'right': [], 'leaf_value': []}
    build_tree(X, y, train_idx, 0, max_depth, min_leaf, node_arrays)

    # Evaluate on validation set
    correct = 0
    for idx in val_idx:
        node = 0
        while node_arrays['feature'][node] != -1:
            feat = node_arrays['feature'][node]
            thr = node_arrays['threshold'][node]
            if X[idx, feat] <= thr:
                node = node_arrays['left'][node]
            else:
                node = node_arrays['right'][node]
        pred = node_arrays['leaf_value'][node]
        if pred == y[idx]:
            correct += 1
    return correct / len(val_idx), node_arrays


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(0.8 * n)
    train_idx = np.arange(split)
    val_idx = np.arange(split, n)

    best_acc = -1.0
    best_params = None
    best_arrays = None

    # Grid search on tuning split
    for max_depth in MAX_DEPTH_GRID:
        for min_leaf in MIN_LEAF_GRID:
            acc, arrays = train_and_eval(X, y, train_idx, val_idx, max_depth, min_leaf)
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_leaf)
                best_arrays = arrays

    # Retrain on all data with best hyperparameters
    max_depth, min_leaf = best_params
    all_idx = np.arange(n)
    node_arrays = {'feature': [], 'threshold': [], 'left': [], 'right': [], 'leaf_value': []}
    build_tree(X, y, all_idx, 0, max_depth, min_leaf, node_arrays)

    # Export weights
    num_nodes = len(node_arrays['feature'])
    d = X.shape[1]
    C = card["classes"]
    magic = 0x44545245  # 'DTRE'
    # Format: magic, d, num_nodes, C (all int32)
    # Then arrays: feature (int32), threshold (float32), left (int32), right (int32), leaf_value (int32)
    out = struct.pack("<4i", magic, d, num_nodes, C)
    out += np.array(node_arrays['feature'], dtype=np.int32).tobytes()
    out += np.array(node_arrays['threshold'], dtype=np.float32).tobytes()
    out += np.array(node_arrays['left'], dtype=np.int32).tobytes()
    out += np.array(node_arrays['right'], dtype=np.int32).tobytes()
    out += np.array(node_arrays['leaf_value'], dtype=np.int32).tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Decision tree inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the predicted class (0 or 1). */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 16 || hd[0] != 0x44545245) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], num_nodes = hd[2], C = hd[3];
    if (C != 2 || d != 14 || num_nodes <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 +
        (long)num_nodes * (4 + 4 + 4 + 4 + 4); /* feature, threshold, left, right, leaf_value */
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const int32_t *feature = hd + 4;
    const float *threshold = (const float *)(feature + num_nodes);
    const int32_t *left = (const int32_t *)(threshold + num_nodes);
    const int32_t *right = (const int32_t *)(left + num_nodes);
    const int32_t *leaf_value = (const int32_t *)(right + num_nodes);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int node = 0;
        while (feature[node] != -1) {
            int f = feature[node];
            float thr = threshold[node];
            if (xi[f] <= thr) node = left[node];
            else node = right[node];
        }
        unsigned char pred = (unsigned char)leaf_value[node];
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```