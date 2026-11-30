```hypothesis
Family: label-dectree (single decision tree with binary splits on binned features).
Why: Adult data has mixed ordinal/categorical features binned to 255 values; a shallow tree (depth 5-6) can capture non-linear interactions missed by linear models, while inference is just a few integer comparisons per item, likely faster than label-linear's dot product. Tuning max_depth and min_samples_leaf on the last 20% of train should yield >0.8524 accuracy. If dev accuracy <=0.8524 or inference cost >=719 Ir/item, the hypothesis fails.
```

```python
import json
import struct
import sys
import numpy as np

MAGIC = 0x44454354  # 'DECT'
SEED = 1

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class Node:
    __slots__ = ("feature", "threshold", "left", "right", "leaf_class", "left_idx", "right_idx")
    def __init__(self, feature=None, threshold=None, left=None, right=None, leaf_class=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.leaf_class = leaf_class
        self.left_idx = -1
        self.right_idx = -1
    def is_leaf(self):
        return self.left is None and self.right is None

def gini_from_counts(counts):
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    return 1.0 - np.sum(p * p)

def build_tree(X, y, indices, depth, max_depth, min_samples_leaf):
    n = len(indices)
    if n == 0:
        return Node(leaf_class=0)
    classes, counts = np.unique(y[indices], return_counts=True)
    majority_class = classes[np.argmax(counts)]
    if depth >= max_depth or n <= min_samples_leaf or len(classes) == 1:
        return Node(leaf_class=int(majority_class))
    
    best_gini = 1.0
    best_feature = -1
    best_threshold = -1
    
    for feat in range(X.shape[1]):
        hist = np.zeros((256, 2), dtype=np.int32)
        for idx in indices:
            v = X[idx, feat]
            c = y[idx]
            hist[v, c] += 1
        cum = np.cumsum(hist, axis=0)
        total_counts = cum[-1]
        total = total_counts.sum()
        for thr in range(255):
            left_counts = cum[thr]
            right_counts = total_counts - left_counts
            left_sum = left_counts.sum()
            right_sum = right_counts.sum()
            if left_sum == 0 or right_sum == 0:
                continue
            gini_left = gini_from_counts(left_counts)
            gini_right = gini_from_counts(right_counts)
            weighted_gini = (left_sum * gini_left + right_sum * gini_right) / total
            if weighted_gini < best_gini:
                best_gini = weighted_gini
                best_feature = feat
                best_threshold = thr
    if best_feature == -1:
        return Node(leaf_class=int(majority_class))
    
    left_mask = X[indices, best_feature] <= best_threshold
    left_indices = indices[left_mask]
    right_indices = indices[~left_mask]
    if len(left_indices) == 0 or len(right_indices) == 0:
        return Node(leaf_class=int(majority_class))
    
    left_child = build_tree(X, y, left_indices, depth + 1, max_depth, min_samples_leaf)
    right_child = build_tree(X, y, right_indices, depth + 1, max_depth, min_samples_leaf)
    return Node(feature=best_feature, threshold=best_threshold, left=left_child, right=right_child)

def flatten_tree(root):
    nodes = []
    def assign(node):
        idx = len(nodes)
        nodes.append(node)
        if not node.is_leaf():
            node.left_idx = assign(node.left)
            node.right_idx = assign(node.right)
        else:
            node.left_idx = -1
            node.right_idx = -1
        return idx
    assign(root)
    return nodes

def predict_tree(root, X):
    n = X.shape[0]
    preds = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        node = root
        while not node.is_leaf():
            if X[i, node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right
        preds[i] = node.leaf_class
    return preds

def write_weights(nodes, num_features, outfile):
    num_nodes = len(nodes)
    header = struct.pack("<IIBBH", MAGIC, num_nodes, 0, num_features, 0)
    node_data = bytearray()
    for node in nodes:
        if node.is_leaf():
            feat = 0
            thr = 0
            left = -1
            right = -1
            leaf = node.leaf_class
        else:
            feat = node.feature
            thr = node.threshold
            left = node.left_idx
            right = node.right_idx
            leaf = 0
        node_data += struct.pack("<BBiiB3x", feat, thr, left, right, leaf)
    with open(outfile, "wb") as f:
        f.write(header)
        f.write(node_data)

def main():
    card = json.load(open(sys.argv[1]))
    train_in = sys.argv[2]
    train_key = sys.argv[3]
    weights_out = sys.argv[4]
    
    X_bytes = b"".join(records(train_in))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_bytes = b"".join(records(train_key))
    y = np.frombuffer(y_bytes, dtype=np.uint8)
    
    n = X.shape[0]
    split = int(n * 0.8)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]
    
    best_acc = -1.0
    best_params = None
    for max_depth in [4, 5, 6, 7]:
        for min_samples_leaf in [1, 10, 20, 50]:
            tree = build_tree(X_train, y_train, np.arange(len(X_train)), 0, max_depth, min_samples_leaf)
            preds = predict_tree(tree, X_tune)
            acc = (preds == y_tune).mean()
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_samples_leaf)
    print(f"Best tuning acc: {best_acc:.4f} with max_depth={best_params[0]}, min_samples_leaf={best_params[1]}", file=sys.stderr)
    
    final_tree = build_tree(X, y, np.arange(n), 0, best_params[0], best_params[1])
    nodes = flatten_tree(final_tree)
    write_weights(nodes, X.shape[1], weights_out)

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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k >> 8) & 255, (k >> 16) & 255, (k >> 24) & 255};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    
    uint32_t magic = wb[0] | (wb[1]<<8) | (wb[2]<<16) | ((uint32_t)wb[3]<<24);
    uint32_t num_nodes = wb[4] | (wb[5]<<8) | (wb[6]<<16) | ((uint32_t)wb[7]<<24);
    uint8_t max_depth = wb[8];
    uint8_t num_features = wb[9];
    uint16_t reserved = wb[10] | (wb[11]<<8);
    (void)max_depth; (void)reserved;
    
    if (magic != 0x44454354) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    if (num_features != 14) { fprintf(stderr, "bad weights: expected 14 features, got %u\n", num_features); return 3; }
    
    long expected = 12 + (long)num_nodes * 16;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }
    
    unsigned char *nodes_buf = wb + 12;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != num_features) {
            fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, num_features);
            return 3;
        }
        int32_t node_idx = 0;
        while (1) {
            unsigned char *nd = nodes_buf + (long)node_idx * 16;
            uint8_t feature = nd[0];
            uint8_t threshold = nd[1];
            int32_t left = *(int32_t*)(nd + 2);
            int32_t right = *(int32_t*)(nd + 6);
            uint8_t leaf_class = nd[10];
            if (left == -1 && right == -1) {
                put_rec(stdout, &leaf_class, 1);
                break;
            }
            uint8_t val = xi[feature];
            if (val <= threshold) {
                node_idx = left;
            } else {
                node_idx = right;
            }
            if (node_idx < 0 || node_idx >= (int32_t)num_nodes) {
                fprintf(stderr, "invalid node index %d at item %ld\n", node_idx, i);
                return 3;
            }
        }
    }
    return 0;
}
```