```hypothesis
We propose a "label-tree" family: a single CART decision tree with max depth tuned on the last 20% of train.in.
Decision trees naturally handle mixed ordinal/categorical features, capture non-linear interactions, and have
extremely fast inference (a few branch predictions per item). The adult dataset is known to benefit from
non-linear boundaries, so we expect to beat label-linear's 0.8524 accuracy. If dev accuracy ≤0.8524 or
inference cost exceeds label-linear by a large margin, the hypothesis fails.
```

```python
"""label-tree: single decision tree for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: int32 magic 0x54524545, int32 num_nodes, then per node 6 int32:
feature, split_type (0=<=, 1==), threshold, left, right, leaf_class.
Ordinal features use <= splits; categorical use == splits."""
import json, struct, sys
import numpy as np

SEED = 1
MIN_SAMPLES_SPLIT = 10
MIN_SAMPLES_LEAF = 5
MAX_DEPTH_CANDIDATES = [3, 4, 5, 6, 7, 8, 9, 10]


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


def build_tree(X, y, feature_types, max_depth):
    n, d = X.shape
    # Node arrays (pre-allocate max possible nodes for full binary tree)
    max_nodes = 2 ** (max_depth + 1)
    feature_arr = np.zeros(max_nodes, dtype=np.int32)
    split_type_arr = np.zeros(max_nodes, dtype=np.int32)
    threshold_arr = np.zeros(max_nodes, dtype=np.int32)
    left_arr = np.full(max_nodes, -1, dtype=np.int32)
    right_arr = np.full(max_nodes, -1, dtype=np.int32)
    leaf_class_arr = np.zeros(max_nodes, dtype=np.int32)
    node_count = 1  # root at index 0

    # Stack of (node_idx, sample_indices, depth)
    stack = [(0, np.arange(n), 0)]

    while stack:
        node_idx, idxs, depth = stack.pop()
        y_node = y[idxs]
        # Compute leaf class (majority)
        classes, counts = np.unique(y_node, return_counts=True)
        leaf_class = classes[np.argmax(counts)]
        leaf_class_arr[node_idx] = leaf_class

        # Stopping conditions
        if depth >= max_depth or len(idxs) < MIN_SAMPLES_SPLIT or len(classes) == 1:
            continue

        best_gini = 1.0
        best_feature = -1
        best_split_type = -1
        best_threshold = -1
        best_left_mask = None

        for j in range(d):
            vals = X[idxs, j]
            if feature_types[j] == "ordinal":
                # Try thresholds 0..254
                # Compute class counts per value
                hist = np.zeros((256, 2), dtype=np.int32)
                for v in range(256):
                    mask = (vals == v)
                    if np.any(mask):
                        yv = y_node[mask]
                        c, cnt = np.unique(yv, return_counts=True)
                        hist[v, c] = cnt
                # Cumulative sums for <= threshold
                cum = np.cumsum(hist, axis=0)
                total_left = cum[:, 0] + cum[:, 1]
                total_right = len(y_node) - total_left
                # Valid thresholds: both sides >= MIN_SAMPLES_LEAF
                valid = (total_left >= MIN_SAMPLES_LEAF) & (total_right >= MIN_SAMPLES_LEAF)
                if not np.any(valid):
                    continue
                gini_left = 1.0 - np.sum((cum / total_left[:, None]) ** 2, axis=1)
                gini_right = 1.0 - np.sum(((hist.sum(axis=0) - cum) / total_right[:, None]) ** 2, axis=1)
                weighted_gini = (total_left * gini_left + total_right * gini_right) / len(y_node)
                # Only consider valid thresholds
                weighted_gini[~valid] = 2.0
                t = np.argmin(weighted_gini)
                if weighted_gini[t] < best_gini:
                    best_gini = weighted_gini[t]
                    best_feature = j
                    best_split_type = 0
                    best_threshold = t
                    best_left_mask = (vals <= t)
            else:  # categorical
                # Try each value 0..255 as equality split
                # We can compute counts per value
                hist = np.zeros((256, 2), dtype=np.int32)
                for v in range(256):
                    mask = (vals == v)
                    if np.any(mask):
                        yv = y_node[mask]
                        c, cnt = np.unique(yv, return_counts=True)
                        hist[v, c] = cnt
                total_left = hist[:, 0] + hist[:, 1]
                total_right = len(y_node) - total_left
                valid = (total_left >= MIN_SAMPLES_LEAF) & (total_right >= MIN_SAMPLES_LEAF)
                if not np.any(valid):
                    continue
                gini_left = 1.0 - np.sum((hist / total_left[:, None]) ** 2, axis=1)
                # Right side counts
                right_hist = hist.sum(axis=0) - hist
                gini_right = 1.0 - np.sum((right_hist / total_right[:, None]) ** 2, axis=1)
                weighted_gini = (total_left * gini_left + total_right * gini_right) / len(y_node)
                weighted_gini[~valid] = 2.0
                v = np.argmin(weighted_gini)
                if weighted_gini[v] < best_gini:
                    best_gini = weighted_gini[v]
                    best_feature = j
                    best_split_type = 1
                    best_threshold = v
                    best_left_mask = (vals == v)

        if best_feature == -1:
            continue  # no valid split

        # Apply split
        left_idxs = idxs[best_left_mask]
        right_idxs = idxs[~best_left_mask]

        feature_arr[node_idx] = best_feature
        split_type_arr[node_idx] = best_split_type
        threshold_arr[node_idx] = best_threshold
        left_arr[node_idx] = node_count
        right_arr[node_idx] = node_count + 1
        node_count += 2
        stack.append((node_count - 1, right_idxs, depth + 1))
        stack.append((node_count - 2, left_idxs, depth + 1))

    # Trim arrays to actual node_count
    return {
        'feature': feature_arr[:node_count],
        'split_type': split_type_arr[:node_count],
        'threshold': threshold_arr[:node_count],
        'left': left_arr[:node_count],
        'right': right_arr[:node_count],
        'leaf_class': leaf_class_arr[:node_count],
    }


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    feature_types = card["input"]["types"]
    n = X.shape[0]

    # Tuning split: last 20% in file order
    split_idx = int(n * 0.8)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    best_depth = MAX_DEPTH_CANDIDATES[0]
    best_acc = -1.0
    rng = np.random.default_rng(SEED)

    for depth in MAX_DEPTH_CANDIDATES:
        tree = build_tree(X_train, y_train, feature_types, depth)
        # Evaluate on validation
        correct = 0
        for i in range(len(X_val)):
            node = 0
            while tree['left'][node] != -1:
                f = tree['feature'][node]
                val = X_val[i, f]
                if tree['split_type'][node] == 0:
                    if val <= tree['threshold'][node]:
                        node = tree['left'][node]
                    else:
                        node = tree['right'][node]
                else:
                    if val == tree['threshold'][node]:
                        node = tree['left'][node]
                    else:
                        node = tree['right'][node]
            if tree['leaf_class'][node] == y_val[i]:
                correct += 1
        acc = correct / len(X_val)
        if acc > best_acc:
            best_acc = acc
            best_depth = depth

    # Retrain on full data
    tree = build_tree(X, y, feature_types, best_depth)

    # Write weights.bin
    num_nodes = len(tree['feature'])
    magic = 0x54524545  # "TREE"
    # Each node: 6 int32
    expected_size = 4 + 4 + num_nodes * 6 * 4
    out = bytearray(expected_size)
    struct.pack_into("<ii", out, 0, magic, num_nodes)
    offset = 8
    for i in range(num_nodes):
        struct.pack_into("<iiiiii", out, offset,
                         tree['feature'][i],
                         tree['split_type'][i],
                         tree['threshold'][i],
                         tree['left'][i],
                         tree['right'][i],
                         tree['leaf_class'][i])
        offset += 24
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes. Output: one byte class (0/1). */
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
    if (nw < 8 || hd[0] != 0x54524545) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t num_nodes = hd[1];
    if (num_nodes <= 0 || nw != 8 + (long)num_nodes * 6 * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const int32_t *nodes = hd + 2;  // flat array: feature, split_type, threshold, left, right, leaf_class per node
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 14) { fprintf(stderr, "item %ld is %u bytes, not 14\n", i, k); return 3; }
        int32_t node = 0;
        while (1) {
            int32_t left = nodes[node * 6 + 3];
            if (left == -1) break;  // leaf
            int32_t feature = nodes[node * 6];
            int32_t split_type = nodes[node * 6 + 1];
            int32_t threshold = nodes[node * 6 + 2];
            int32_t right = nodes[node * 6 + 4];
            uint8_t val = xi[feature];
            if (split_type == 0) {
                node = (val <= threshold) ? left : right;
            } else {
                node = (val == threshold) ? left : right;
            }
        }
        unsigned char cls = (unsigned char)nodes[node * 6 + 5];
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```