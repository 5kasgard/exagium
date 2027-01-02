```hypothesis
Family: label-tree. A shallow decision tree (max depth 6) with axis-aligned splits on the 64 quantized time-series samples.
Why: Anomalies (spike, level shift, frequency change) create non-linear patterns in the 64-byte window that a linear model cannot capture; a tree can isolate them with a few threshold checks on individual samples.
Failure signal: If dev accuracy does not exceed label-linear by at least 1%, the anomalies are not separable by simple per-sample thresholds.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
VAL_FRACTION = 0.2
MAX_DEPTH_CANDIDATES = [3, 4, 5, 6, 7, 8]
MIN_LEAF_CANDIDATES = [5, 10, 20]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class Node:
    __slots__ = ("is_leaf", "class_label", "feature", "threshold", "left", "right", "index")
    def __init__(self, is_leaf, class_label=None, feature=None, threshold=None, left=None, right=None):
        self.is_leaf = is_leaf
        self.class_label = class_label
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.index = -1

def gini_impurity(y):
    if len(y) == 0:
        return 0.0
    p = y.mean()
    return 1.0 - p*p - (1.0-p)*(1.0-p)

def find_best_split(X, y, min_leaf):
    n, d = X.shape
    parent_gini = gini_impurity(y)
    best_gain = -1.0
    best_feat = -1
    best_thresh = -1

    for feat in range(d):
        vals = X[:, feat]
        order = np.argsort(vals)
        sorted_vals = vals[order]
        sorted_y = y[order]
        # unique values and their last occurrence indices
        uniq_vals, uniq_idx = np.unique(sorted_vals, return_index=True)
        # last index for each unique value
        last_idx = np.append(uniq_idx[1:] - 1, n - 1)
        # cumulative counts and sums
        cum_counts = np.arange(1, n+1, dtype=np.int32)
        cum_sums = np.cumsum(sorted_y)
        total_sum = cum_sums[-1]
        total_cnt = n

        for u_val, u_last in zip(uniq_vals[:-1], last_idx[:-1]):  # cannot split after max value
            thresh = u_val + 1
            left_cnt = u_last + 1
            right_cnt = total_cnt - left_cnt
            if left_cnt < min_leaf or right_cnt < min_leaf:
                continue
            left_sum = cum_sums[u_last]
            right_sum = total_sum - left_sum
            gini_left = 1.0 - (left_sum/left_cnt)**2 - ((left_cnt-left_sum)/left_cnt)**2
            gini_right = 1.0 - (right_sum/right_cnt)**2 - ((right_cnt-right_sum)/right_cnt)**2
            weighted_gini = (left_cnt * gini_left + right_cnt * gini_right) / total_cnt
            gain = parent_gini - weighted_gini
            if gain > best_gain:
                best_gain = gain
                best_feat = feat
                best_thresh = thresh

    if best_gain <= 1e-12:
        return None, None, None
    return best_feat, best_thresh, best_gain

def build_tree(X, y, depth, max_depth, min_leaf):
    # stopping criteria
    if depth >= max_depth or len(y) < 2 * min_leaf or gini_impurity(y) == 0.0:
        return Node(True, class_label=int(np.round(y.mean())))

    feat, thresh, _ = find_best_split(X, y, min_leaf)
    if feat is None:
        return Node(True, class_label=int(np.round(y.mean())))

    mask = X[:, feat] < thresh
    left = build_tree(X[mask], y[mask], depth+1, max_depth, min_leaf)
    right = build_tree(X[~mask], y[~mask], depth+1, max_depth, min_leaf)
    return Node(False, feature=feat, threshold=thresh, left=left, right=right)

def flatten_preorder(node, nodes_list):
    node.index = len(nodes_list)
    nodes_list.append(node)
    if not node.is_leaf:
        flatten_preorder(node.left, nodes_list)
        flatten_preorder(node.right, nodes_list)

def evaluate_tree(root, X):
    preds = np.zeros(X.shape[0], dtype=np.int64)
    for i in range(X.shape[0]):
        node = root
        while not node.is_leaf:
            if X[i, node.feature] < node.threshold:
                node = node.left
            else:
                node = node.right
        preds[i] = node.class_label
    return preds

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    n = X.shape[0]
    val_size = int(n * VAL_FRACTION)
    train_X, val_X = X[:-val_size], X[-val_size:]
    train_y, val_y = y[:-val_size], y[-val_size:]

    best_acc = -1.0
    best_params = None
    for max_depth in MAX_DEPTH_CANDIDATES:
        for min_leaf in MIN_LEAF_CANDIDATES:
            root = build_tree(train_X, train_y, 0, max_depth, min_leaf)
            preds = evaluate_tree(root, val_X)
            acc = (preds == val_y).mean()
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_leaf)

    # retrain on all data with best params
    max_depth, min_leaf = best_params
    root = build_tree(X, y, 0, max_depth, min_leaf)

    # flatten
    nodes = []
    flatten_preorder(root, nodes)

    # write weights.bin
    # header: magic (0x54524545), num_nodes, num_features, num_classes
    magic = 0x54524545
    num_nodes = len(nodes)
    num_features = card["input"]["bytes"]
    num_classes = card["classes"]
    header = struct.pack("<4i", magic, num_nodes, num_features, num_classes)

    node_bytes = bytearray()
    for node in nodes:
        if node.is_leaf:
            node_bytes += struct.pack("<BBBBii", 1, node.class_label, 0, 0, 0, 0)
        else:
            node_bytes += struct.pack("<BBBBii", 0, 0, node.feature, node.threshold, node.left.index, node.right.index)

    open(sys.argv[4], "wb").write(header + node_bytes)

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

typedef struct {
    uint8_t is_leaf;
    uint8_t class_label;
    uint8_t feature;
    uint8_t threshold;
    int32_t left;
    int32_t right;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x54524545) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t num_nodes = hd[1], num_features = hd[2], num_classes = hd[3];
    if (num_nodes <= 0 || num_features != 64 || num_classes != 2) { fprintf(stderr, "bad header\n"); return 3; }
    size_t expected = 16 + (size_t)num_nodes * 12;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node *)(wb + 16);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != num_features) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, num_features); return 3; }
        int node_idx = 0;
        while (1) {
            Node *nd = &nodes[node_idx];
            if (nd->is_leaf) {
                unsigned char out = (unsigned char)nd->class_label;
                put_rec(stdout, &out, 1);
                break;
            }
            if (xi[nd->feature] < nd->threshold) node_idx = nd->left;
            else node_idx = nd->right;
        }
    }
    return 0;
}
```