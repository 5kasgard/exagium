```hypothesis
Propose a "label-tree" family: a single CART decision tree with max depth tuned on the last 20% of train.in.
Decision trees capture non-linear pixel interactions (e.g., strokes) that linear models miss.
On optdigits, a tuned tree (depth ~10-12) should exceed label-linear's 0.9613 dev accuracy while keeping inference cost O(depth) ~ few hundred instructions per item.
Failure: if dev accuracy ≤ 0.965 or inference cost exceeds label-linear by >2×.
```

```python
"""label-tree: CART decision tree for fixed-size byte items.
train.py card.json train.in train.key weights.bin
Deterministic (fixed seed), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
np.random.seed(SEED)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def gini_impurity(y_idx):
    """y_idx: 1D array of class labels"""
    if len(y_idx) == 0:
        return 0.0
    _, counts = np.unique(y_idx, return_counts=True)
    probs = counts / len(y_idx)
    return 1.0 - np.sum(probs * probs)


def build_tree(X, y, indices, depth, max_depth, min_samples_split=5):
    """Returns node index in global nodes list."""
    global nodes
    n = len(indices)
    # Stopping criteria
    if depth >= max_depth or n < min_samples_split:
        # leaf: majority class
        classes, counts = np.unique(y[indices], return_counts=True)
        majority = classes[np.argmax(counts)]
        nodes.append((1, 0, 0, int(majority), 0))
        return len(nodes) - 1

    # Check if pure
    if np.all(y[indices] == y[indices[0]]):
        nodes.append((1, 0, 0, int(y[indices[0]]), 0))
        return len(nodes) - 1

    # Find best split
    best_gini = float('inf')
    best_feat = -1
    best_thresh = -1
    best_left_idx = None
    best_right_idx = None

    # For each feature (0..63)
    for feat in range(X.shape[1]):
        vals = X[indices, feat]
        # Possible thresholds: 1..16 (since values 0..16)
        # We can compute unique values present to reduce thresholds
        unique_vals = np.unique(vals)
        if len(unique_vals) <= 1:
            continue
        # Try thresholds between min and max
        for t in range(1, 17):  # 1..16 inclusive
            left_mask = vals <= t
            right_mask = vals > t
            if not np.any(left_mask) or not np.any(right_mask):
                continue
            left_indices = indices[left_mask]
            right_indices = indices[right_mask]
            # Weighted Gini
            gini = (len(left_indices) * gini_impurity(y[left_indices]) +
                    len(right_indices) * gini_impurity(y[right_indices])) / n
            if gini < best_gini:
                best_gini = gini
                best_feat = feat
                best_thresh = t
                best_left_idx = left_indices
                best_right_idx = right_indices

    if best_feat == -1:  # no valid split
        classes, counts = np.unique(y[indices], return_counts=True)
        majority = classes[np.argmax(counts)]
        nodes.append((1, 0, 0, int(majority), 0))
        return len(nodes) - 1

    # Build children
    left_child = build_tree(X, y, best_left_idx, depth + 1, max_depth, min_samples_split)
    right_child = build_tree(X, y, best_right_idx, depth + 1, max_depth, min_samples_split)
    # Internal node
    nodes.append((0, best_feat, best_thresh, left_child, right_child))
    return len(nodes) - 1


def predict_tree(X_row, root_idx):
    """Traverse tree for a single row (64 bytes)."""
    node_idx = root_idx
    while True:
        is_leaf, feat, thresh, left, right = nodes[node_idx]
        if is_leaf:
            return left  # class stored in left
        if X_row[feat] <= thresh:
            node_idx = left
        else:
            node_idx = right


def main():
    global nodes
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)

    # Tuning split: last 20% in file order
    val_size = n // 5
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    # Candidate max depths
    candidate_depths = list(range(5, 16))  # 5..15
    best_depth = candidate_depths[0]
    best_acc = -1.0

    for d in candidate_depths:
        nodes = []
        build_tree(X, y, train_idx, 0, d)
        root = 0
        # Validate
        correct = 0
        for i in val_idx:
            pred = predict_tree(X[i], root)
            if pred == y[i]:
                correct += 1
        acc = correct / len(val_idx)
        if acc > best_acc:
            best_acc = acc
            best_depth = d

    # Final training on all data
    nodes = []
    build_tree(X, y, np.arange(n), 0, best_depth)
    root = 0

    # Write weights.bin
    # Magic: 0x54524545 ("TREE" little-endian), num_nodes, then nodes (12 bytes each)
    num_nodes = len(nodes)
    magic = 0x54524545
    expected_size = 4 + 4 + 12 * num_nodes
    out = bytearray()
    out += struct.pack("<II", magic, num_nodes)
    for node in nodes:
        is_leaf, feat, thresh, left, right = node
        out += struct.pack("<BBBBii", is_leaf, feat, thresh, 0, left, right)
    if len(out) != expected_size:
        sys.exit("weights size mismatch")
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (pixels). Output: 1 byte class.
 * Weights format: magic(0x54524545), num_nodes, then nodes:
 *   uint8 is_leaf, feature, threshold, padding; int32 left, right.
 * For leaf: is_leaf=1, left=class, right=0. */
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
    if (nw < 8) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    if (magic != 0x54524545) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t num_nodes = wb[4] | wb[5] << 8 | wb[6] << 16 | (uint32_t)wb[7] << 24;
    if (nw != 8 + 12L * num_nodes) { fprintf(stderr, "bad weights size\n"); return 3; }

    // Load nodes
    uint8_t *is_leaf = malloc(num_nodes);
    uint8_t *feature = malloc(num_nodes);
    uint8_t *threshold = malloc(num_nodes);
    int32_t *left = malloc(num_nodes * sizeof(int32_t));
    int32_t *right = malloc(num_nodes * sizeof(int32_t));
    const unsigned char *p = wb + 8;
    for (uint32_t i = 0; i < num_nodes; i++) {
        is_leaf[i] = p[0];
        feature[i] = p[1];
        threshold[i] = p[2];
        // p[3] padding
        left[i] = (int32_t)(p[4] | p[5] << 8 | p[6] << 16 | (uint32_t)p[7] << 24);
        right[i] = (int32_t)(p[8] | p[9] << 8 | p[10] << 16 | (uint32_t)p[11] << 24);
        p += 12;
    }
    free(wb);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        int node = 0;
        while (!is_leaf[node]) {
            if (xi[feature[node]] <= threshold[node]) node = left[node];
            else node = right[node];
        }
        unsigned char pred = (unsigned char)left[node]; // class stored in left
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```