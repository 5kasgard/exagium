```hypothesis
Family: label-tree (single decision tree with greedy Gini splits on byte features).
Why: Tabular data with 14 byte-wide features (ordinal quantiles + categorical indices) often has non-linear interactions that a single tree captures better than a linear model, while remaining extremely fast at inference (a few branch comparisons per item). We tune max_depth, min_samples_leaf, min_samples_split on the last 20% of train.in, then retrain on all data.
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or inference cost ≥ label-linear.
```
```python
"""label-tree: single decision tree for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (fixed seed), single thread, stdlib + numpy only.
Weights format: magic 0x54524545, num_nodes, num_features, num_classes,
then per node (12 bytes): uint8 is_leaf, feature, threshold, class_label; int32 left, right.
"""
import json, struct, sys
import numpy as np

SEED = 1
# Hyperparameter grid for tuning split (last 20% of train.in)
MAX_DEPTH_GRID = [3, 4, 5, 6, 7, 8, 9, 10]
MIN_SAMPLES_LEAF_GRID = [1, 5, 10, 20]
MIN_SAMPLES_SPLIT_GRID = [2, 5, 10, 20]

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

def find_best_split(X, y, indices, n_features, n_classes):
    best_gain = -1.0
    best_feature = -1
    best_threshold = -1
    parent_counts = np.bincount(y[indices], minlength=n_classes)
    parent_impurity = gini_impurity(parent_counts)
    n_samples = len(indices)
    for feat in range(n_features):
        vals = X[indices, feat]
        # Histogram per class
        hist = np.zeros((256, n_classes), dtype=np.int64)
        for c in range(n_classes):
            mask = (y[indices] == c)
            if np.any(mask):
                hist[:, c] = np.bincount(vals[mask], minlength=256)
        # Cumulative sums for thresholds 0..254
        cum = np.cumsum(hist, axis=0)
        total = cum[-1]
        for thr in range(255):
            left_counts = cum[thr]
            right_counts = total - left_counts
            n_left = left_counts.sum()
            n_right = right_counts.sum()
            if n_left == 0 or n_right == 0:
                continue
            gain = parent_impurity - (n_left / n_samples) * gini_impurity(left_counts) - (n_right / n_samples) * gini_impurity(right_counts)
            if gain > best_gain:
                best_gain = gain
                best_feature = feat
                best_threshold = thr
    return best_feature, best_threshold, best_gain

def build_tree(X, y, indices, max_depth, min_samples_split, min_samples_leaf, n_features, n_classes):
    nodes = []  # each node: dict with keys: is_leaf, feature, threshold, class_label, left, right, depth
    root = {'is_leaf': False, 'feature': 0, 'threshold': 0, 'class_label': 0,
            'left': -1, 'right': -1, 'depth': 0, 'indices': indices}
    nodes.append(root)
    stack = [0]
    while stack:
        node_idx = stack.pop()
        node = nodes[node_idx]
        idxs = node['indices']
        depth = node['depth']
        n = len(idxs)
        # Stopping conditions
        if depth >= max_depth or n < min_samples_split:
            node['is_leaf'] = True
            node['class_label'] = int(np.bincount(y[idxs]).argmax())
            continue
        # Check if pure
        if np.all(y[idxs] == y[idxs[0]]):
            node['is_leaf'] = True
            node['class_label'] = int(y[idxs[0]])
            continue
        # Find best split
        feat, thr, gain = find_best_split(X, y, idxs, n_features, n_classes)
        if gain <= 0 or feat == -1:
            node['is_leaf'] = True
            node['class_label'] = int(np.bincount(y[idxs]).argmax())
            continue
        # Partition
        vals = X[idxs, feat]
        left_mask = vals <= thr
        right_mask = ~left_mask
        n_left = left_mask.sum()
        n_right = right_mask.sum()
        if n_left < min_samples_leaf or n_right < min_samples_leaf:
            node['is_leaf'] = True
            node['class_label'] = int(np.bincount(y[idxs]).argmax())
            continue
        left_indices = idxs[left_mask]
        right_indices = idxs[right_mask]
        # Create children
        node['is_leaf'] = False
        node['feature'] = feat
        node['threshold'] = thr
        left_node = {'is_leaf': False, 'feature': 0, 'threshold': 0, 'class_label': 0,
                     'left': -1, 'right': -1, 'depth': depth + 1, 'indices': left_indices}
        right_node = {'is_leaf': False, 'feature': 0, 'threshold': 0, 'class_label': 0,
                      'left': -1, 'right': -1, 'depth': depth + 1, 'indices': right_indices}
        left_idx = len(nodes)
        right_idx = len(nodes) + 1
        nodes.append(left_node)
        nodes.append(right_node)
        node['left'] = left_idx
        node['right'] = right_idx
        stack.append(right_idx)
        stack.append(left_idx)
    # Remove temporary indices
    for node in nodes:
        node.pop('indices', None)
        node.pop('depth', None)
    return nodes

def evaluate_tree(nodes, X, y, indices):
    correct = 0
    for i in indices:
        node_idx = 0
        while True:
            node = nodes[node_idx]
            if node['is_leaf']:
                if node['class_label'] == y[i]:
                    correct += 1
                break
            feat = node['feature']
            thr = node['threshold']
            if X[i, feat] <= thr:
                node_idx = node['left']
            else:
                node_idx = node['right']
    return correct / len(indices)

def write_weights(nodes, n_features, n_classes, path):
    num_nodes = len(nodes)
    magic = 0x54524545  # 'TREE'
    header = struct.pack("<4I", magic, num_nodes, n_features, n_classes)
    body = bytearray()
    for node in nodes:
        is_leaf = 1 if node['is_leaf'] else 0
        feat = node['feature']
        thr = node['threshold']
        cls = node['class_label'] if node['is_leaf'] else 0
        left = node['left']
        right = node['right']
        body += struct.pack("<4B2i", is_leaf, feat, thr, cls, left, right)
    with open(path, "wb") as f:
        f.write(header + body)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_samples, n_features = X.shape
    n_classes = card["classes"]
    rng = np.random.default_rng(SEED)
    # Tuning split: last 20% in file order
    tune_size = n_samples // 5
    train_idx = np.arange(n_samples - tune_size)
    tune_idx = np.arange(n_samples - tune_size, n_samples)
    # Grid search
    best_acc = -1.0
    best_params = None
    for max_depth in MAX_DEPTH_GRID:
        for min_leaf in MIN_SAMPLES_LEAF_GRID:
            for min_split in MIN_SAMPLES_SPLIT_GRID:
                nodes = build_tree(X, y, train_idx, max_depth, min_split, min_leaf, n_features, n_classes)
                acc = evaluate_tree(nodes, X, y, tune_idx)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (max_depth, min_split, min_leaf)
    # Retrain on all data
    all_idx = np.arange(n_samples)
    final_nodes = build_tree(X, y, all_idx, *best_params, n_features, n_classes)
    write_weights(final_nodes, n_features, n_classes, sys.argv[4])

if __name__ == "__main__":
    main()
```
```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (d=14). Output: 1 byte class index. */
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
    uint8_t feature;
    uint8_t threshold;
    uint8_t class_label;
    int32_t left;
    int32_t right;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wbuf;
    if (hd[0] != 0x54524545) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t num_nodes = hd[1], d = hd[2], C = hd[3];
    if (d != 14 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 16 + num_nodes * 12;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node *)(wbuf + 16);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        uint32_t node_idx = 0;
        while (1) {
            Node *nd = &nodes[node_idx];
            if (nd->is_leaf) {
                put_rec(stdout, &nd->class_label, 1);
                break;
            }
            if (xi[nd->feature] <= nd->threshold)
                node_idx = nd->left;
            else
                node_idx = nd->right;
        }
    }
    return 0;
}
```