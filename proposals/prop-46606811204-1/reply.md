```hypothesis
Propose "label-tree": a single deterministic decision tree (max depth ~10, min samples leaf ~5) trained with Gini impurity on raw pixel values (0..16). Decision trees capture non-linear pixel interactions that linear models miss, and inference is just a few integer comparisons per item – faster than MLP. Hyperparameters are chosen on the last 20% of train.in (tuning split) then retrained on all data. If dev accuracy ≤ 0.961 (label-linear), the hypothesis fails.
```

```python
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


class Node:
    __slots__ = ("feature", "threshold", "left", "right", "is_leaf", "class_label")

    def __init__(self, feature=-1, threshold=0, left=None, right=None, class_label=0):
        self.feature = feature          # -1 for leaf
        self.threshold = threshold      # class label if leaf
        self.left = left
        self.right = right
        self.is_leaf = (feature == -1)
        self.class_label = class_label


def gini(y):
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)


def best_split(X, y, feature_indices):
    n, d = X.shape
    best_gain = -1.0
    best_feat = -1
    best_thresh = 0
    parent_gini = gini(y)
    for feat in feature_indices:
        vals = X[:, feat]
        uniq = np.unique(vals)
        # thresholds are midpoints between consecutive unique values
        for i in range(len(uniq) - 1):
            thresh = (uniq[i] + uniq[i + 1]) / 2.0
            mask = vals <= thresh
            if mask.sum() == 0 or (~mask).sum() == 0:
                continue
            gain = parent_gini - (mask.sum() * gini(y[mask]) + (~mask).sum() * gini(y[~mask])) / n
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_feat = feat
                best_thresh = thresh
            # tie-breaking: smaller feature index, then smaller threshold (automatic by loop order)
    return best_feat, best_thresh, best_gain


def build_tree(X, y, depth, max_depth, min_samples_leaf):
    n = len(y)
    # stopping criteria
    if depth >= max_depth or n < 2 * min_samples_leaf or gini(y) == 0.0:
        # leaf: majority class (smallest label on tie)
        counts = np.bincount(y, minlength=10)
        cls = int(np.argmax(counts))
        return Node(class_label=cls)

    feature_indices = np.arange(X.shape[1])
    feat, thresh, gain = best_split(X, y, feature_indices)
    if gain <= 1e-12:
        counts = np.bincount(y, minlength=10)
        cls = int(np.argmax(counts))
        return Node(class_label=cls)

    mask = X[:, feat] <= thresh
    left = build_tree(X[mask], y[mask], depth + 1, max_depth, min_samples_leaf)
    right = build_tree(X[~mask], y[~mask], depth + 1, max_depth, min_samples_leaf)
    return Node(feature=feat, threshold=thresh, left=left, right=right)


def flatten_tree(root):
    """BFS flatten: returns list of (feature, threshold, left_idx, right_idx).
    For leaf: feature=-1, threshold=class_label, left=right=-1."""
    nodes = []
    queue = [(root, 0)]
    while queue:
        node, idx = queue.pop(0)
        if node.is_leaf:
            nodes.append((-1, node.class_label, -1, -1))
        else:
            left_idx = len(nodes) + 1
            right_idx = left_idx + 1
            nodes.append((node.feature, node.threshold, left_idx, right_idx))
            queue.append((node.left, left_idx))
            queue.append((node.right, right_idx))
    return nodes


def evaluate_tree(nodes, X):
    """nodes from flatten_tree, X is (n, d) uint8. Returns predictions."""
    n = X.shape[0]
    preds = np.zeros(n, dtype=np.int64)
    for i in range(n):
        xi = X[i]
        idx = 0
        while True:
            feat, thresh, left, right = nodes[idx]
            if feat == -1:
                preds[i] = thresh
                break
            if xi[feat] <= thresh:
                idx = left
            else:
                idx = right
    return preds


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # tuning split: last 20% in file order
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    # hyperparameter grid
    best_acc = -1.0
    best_params = (10, 5)
    for max_depth in [5, 6, 7, 8, 9, 10, 12, 15]:
        for min_leaf in [1, 2, 5, 10]:
            tree = build_tree(X_train, y_train, 0, max_depth, min_leaf)
            nodes = flatten_tree(tree)
            preds = evaluate_tree(nodes, X_tune)
            acc = (preds == y_tune).mean()
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_leaf)

    # retrain on all data
    max_depth, min_leaf = best_params
    final_tree = build_tree(X, y, 0, max_depth, min_leaf)
    nodes = flatten_tree(final_tree)

    # serialize: magic, num_nodes, then per node: feature (int32), threshold (float32), left (int32), right (int32)
    # threshold stored as float32 for splits, but for leaf it's class label (int). We'll store as float32 and cast.
    magic = 0x54524545  # "TREE" in little-endian bytes: 0x45,0x45,0x52,0x54
    num_nodes = len(nodes)
    out = struct.pack("<II", magic, num_nodes)
    for feat, thresh, left, right in nodes:
        out += struct.pack("<ifii", feat, float(thresh), left, right)

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Decision tree inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels 0..16). Output: one byte class. */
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
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x54524545) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t num_nodes = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    long expected = 8 + (long)num_nodes * 16;  // each node: int32, float32, int32, int32 = 16 bytes
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    int32_t *feat = (int32_t *)(wb + 8);
    float *thresh = (float *)(wb + 8 + 4 * num_nodes);
    int32_t *left = (int32_t *)(wb + 8 + 8 * num_nodes);
    int32_t *right = (int32_t *)(wb + 8 + 12 * num_nodes);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        int idx = 0;
        while (1) {
            int f = feat[idx];
            if (f == -1) {
                out_byte = (unsigned char)thresh[idx];
                break;
            }
            float t = thresh[idx];
            if (xi[f] <= t) idx = left[idx];
            else idx = right[idx];
        }
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```