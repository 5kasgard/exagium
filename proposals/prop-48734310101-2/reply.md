```hypothesis
We propose a decision tree family "label-tree". A single CART decision tree with tuned max depth and min samples per leaf captures non-linear feature interactions in the Adult dataset better than a linear model, while inference requires only a few integer comparisons per record. Hyperparameters (max_depth, min_samples_leaf) are chosen on the last 20% of train.in, then the tree is retrained on all data. If dev accuracy does not exceed label-linear (0.8524) or inference cost exceeds label-linear (719 Ir/item), the model fails.
```

```python
"""label-tree: single decision tree for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic, single-threaded, numpy only. Uses Gini impurity, threshold splits on all features (treated as ordinal).
Tunes max_depth in {3,4,5,6,7,8} and min_samples_leaf in {1,5,10,20,50} on last 20% of train.in, then retrains on all.
Weights format: magic 0x44545245, int32 num_nodes, max_depth, num_features, num_classes; then per node (int32 left, right; uint8 feature, threshold, is_leaf, class)."""
import json, struct, sys
import numpy as np

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class TreeBuilder:
    def __init__(self, max_depth, min_samples_leaf, num_features, num_classes):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.num_features = num_features
        self.num_classes = num_classes
        self.nodes = []  # each node: (left, right, feature, threshold, is_leaf, class_label)

    def build(self, X, y, indices, depth):
        n = len(indices)
        # stopping criteria
        if depth == self.max_depth or n < 2 * self.min_samples_leaf:
            return self._make_leaf(y[indices])
        # check if pure
        unique_classes = np.unique(y[indices])
        if len(unique_classes) == 1:
            return self._make_leaf(y[indices])

        best_gini = 1.0
        best_feature = -1
        best_threshold = -1
        best_left_mask = None

        for f in range(self.num_features):
            vals = X[indices, f]
            labels = y[indices]
            # histograms for class 0 and 1
            hist_total = np.bincount(vals, minlength=256)
            hist_class1 = np.bincount(vals, weights=(labels == 1).astype(np.float64), minlength=256)
            hist_class0 = hist_total - hist_class1
            cum_total = np.cumsum(hist_total)
            cum_class1 = np.cumsum(hist_class1)
            cum_class0 = np.cumsum(hist_class0)
            total_class1 = cum_class1[-1]
            total_class0 = cum_class0[-1]
            total = n

            for t in range(255):  # threshold 0..254
                left_total = cum_total[t]
                if left_total < self.min_samples_leaf:
                    continue
                right_total = total - left_total
                if right_total < self.min_samples_leaf:
                    continue
                left_class1 = cum_class1[t]
                left_class0 = cum_class0[t]
                right_class1 = total_class1 - left_class1
                right_class0 = total_class0 - left_class0

                # Gini impurity
                if left_total > 0:
                    p1 = left_class1 / left_total
                    p0 = left_class0 / left_total
                    gini_left = 1.0 - p0 * p0 - p1 * p1
                else:
                    gini_left = 0.0
                if right_total > 0:
                    p1 = right_class1 / right_total
                    p0 = right_class0 / right_total
                    gini_right = 1.0 - p0 * p0 - p1 * p1
                else:
                    gini_right = 0.0

                weighted_gini = (left_total * gini_left + right_total * gini_right) / total
                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feature = f
                    best_threshold = t
                    best_left_mask = vals <= t

        if best_feature == -1:
            return self._make_leaf(y[indices])

        left_indices = indices[best_left_mask]
        right_indices = indices[~best_left_mask]
        left_child = self.build(X, y, left_indices, depth + 1)
        right_child = self.build(X, y, right_indices, depth + 1)

        node_idx = len(self.nodes)
        self.nodes.append((left_child, right_child, best_feature, best_threshold, 0, 0))
        return node_idx

    def _make_leaf(self, y_vals):
        # majority class
        counts = np.bincount(y_vals, minlength=self.num_classes)
        class_label = int(np.argmax(counts))
        node_idx = len(self.nodes)
        self.nodes.append((-1, -1, 0, 0, 1, class_label))
        return node_idx

    def get_root(self):
        return len(self.nodes) - 1

    def serialize(self):
        # header: magic, num_nodes, max_depth, num_features, num_classes
        header = struct.pack("<5i", 0x44545245, len(self.nodes), self.max_depth, self.num_features, self.num_classes)
        node_data = bytearray()
        for left, right, feature, threshold, is_leaf, class_label in self.nodes:
            node_data += struct.pack("<iiBBBB", left, right, feature, threshold, is_leaf, class_label)
        return header + node_data

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    d = card["input"]["bytes"]
    C = card["classes"]

    # split: last 20% for tuning
    split = int(0.8 * n)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    train_indices = np.arange(split)
    val_indices = np.arange(split, n)

    # hyperparameter grid
    max_depths = [3, 4, 5, 6, 7, 8]
    min_samples_leafs = [1, 5, 10, 20, 50]
    best_acc = -1.0
    best_params = None
    best_tree = None

    for max_depth in max_depths:
        for min_samples_leaf in min_samples_leafs:
            builder = TreeBuilder(max_depth, min_samples_leaf, d, C)
            builder.build(X_train, y_train, train_indices, 0)
            # evaluate on validation
            root = builder.get_root()
            correct = 0
            for idx in val_indices:
                node_idx = root
                while True:
                    left, right, feature, threshold, is_leaf, class_label = builder.nodes[node_idx]
                    if is_leaf:
                        if class_label == y[idx]:
                            correct += 1
                        break
                    val = X[idx, feature]
                    if val <= threshold:
                        node_idx = left
                    else:
                        node_idx = right
            acc = correct / len(val_indices)
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_samples_leaf)
                best_tree = builder.nodes[:]  # copy
                best_root = root

    # retrain on all data with best params
    max_depth, min_samples_leaf = best_params
    builder = TreeBuilder(max_depth, min_samples_leaf, d, C)
    builder.build(X, y, np.arange(n), 0)
    root = builder.get_root()

    # serialize
    out = builder.serialize()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: one byte class index.
 * Weights format: magic 0x44545245, int32 num_nodes, max_depth, num_features, num_classes;
 * then per node: int32 left, right; uint8 feature, threshold, is_leaf, class_label. */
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
    int32_t left;
    int32_t right;
    uint8_t feature;
    uint8_t threshold;
    uint8_t is_leaf;
    uint8_t class_label;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x44545245) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t num_nodes = hdr[1];
    int32_t max_depth = hdr[2];
    int32_t d = hdr[3];
    int32_t C = hdr[4];
    (void)max_depth; (void)C;
    long expected = 20 + (long)num_nodes * 12;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node *)(wb + 20);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int node_idx = num_nodes - 1;  // root is last node
        while (1) {
            Node *nd = &nodes[node_idx];
            if (nd->is_leaf) {
                put_rec(stdout, &nd->class_label, 1);
                break;
            }
            uint8_t val = xi[nd->feature];
            if (val <= nd->threshold) node_idx = nd->left;
            else node_idx = nd->right;
            if (node_idx < 0 || node_idx >= num_nodes) { fprintf(stderr, "invalid child index\n"); return 3; }
        }
    }
    return 0;
}
```