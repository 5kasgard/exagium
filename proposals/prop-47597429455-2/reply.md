```hypothesis
A single decision tree (label-dtree) operating directly on the 14 raw bytes: ordinal features split by ≤ threshold, categorical by == category. Hyperparameters (max_depth, min_samples_split, min_samples_leaf) are tuned on the last 20% of train.in. The tree avoids one-hot expansion, so inference is a few branch instructions per item. It should match label-linear accuracy (~0.852) at lower CPU cost. Failure if dev accuracy < 0.84 or Ir/item > label-linear.
```

```python
import json, struct, sys
import numpy as np

SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class Node:
    __slots__ = ("is_leaf", "class_label", "feature", "split_type", "threshold", "left", "right")
    def __init__(self, is_leaf, class_label=0, feature=0, split_type=0, threshold=0, left=-1, right=-1):
        self.is_leaf = is_leaf
        self.class_label = class_label
        self.feature = feature
        self.split_type = split_type
        self.threshold = threshold
        self.left = left
        self.right = right

def gini(y, idx):
    if len(idx) == 0:
        return 0.0
    _, counts = np.unique(y[idx], return_counts=True)
    p = counts / len(idx)
    return 1.0 - np.sum(p * p)

def build_tree(X, y, idx, depth, max_depth, min_samples_split, min_samples_leaf, types):
    n = len(idx)
    if n < min_samples_split or depth == max_depth:
        cls = np.bincount(y[idx], minlength=2).argmax()
        return Node(True, class_label=cls)

    best_gini = gini(y, idx)
    best_split = None

    for feat in range(X.shape[1]):
        vals = X[idx, feat]
        if types[feat] == "ordinal":
            uniq = np.unique(vals)
            for thr in uniq[:-1]:
                left_mask = vals <= thr
                right_mask = ~left_mask
                nl, nr = left_mask.sum(), right_mask.sum()
                if nl < min_samples_leaf or nr < min_samples_leaf:
                    continue
                weighted = (nl * gini(y, idx[left_mask]) + nr * gini(y, idx[right_mask])) / n
                if weighted < best_gini:
                    best_gini = weighted
                    best_split = (feat, 0, thr, left_mask, right_mask)
        else:  # categorical
            uniq = np.unique(vals)
            for cat in uniq:
                left_mask = vals == cat
                right_mask = ~left_mask
                nl, nr = left_mask.sum(), right_mask.sum()
                if nl < min_samples_leaf or nr < min_samples_leaf:
                    continue
                weighted = (nl * gini(y, idx[left_mask]) + nr * gini(y, idx[right_mask])) / n
                if weighted < best_gini:
                    best_gini = weighted
                    best_split = (feat, 1, cat, left_mask, right_mask)

    if best_split is None:
        cls = np.bincount(y[idx], minlength=2).argmax()
        return Node(True, class_label=cls)

    feat, split_type, thr, left_mask, right_mask = best_split
    left_idx = idx[left_mask]
    right_idx = idx[right_mask]

    node = Node(False, feature=feat, split_type=split_type, threshold=thr)
    node.left = build_tree(X, y, left_idx, depth+1, max_depth, min_samples_split, min_samples_leaf, types)
    node.right = build_tree(X, y, right_idx, depth+1, max_depth, min_samples_split, min_samples_leaf, types)
    return node

def flatten_tree(node, nodes_list):
    idx = len(nodes_list)
    nodes_list.append(node)
    if not node.is_leaf:
        node.left = flatten_tree(node.left, nodes_list)
        node.right = flatten_tree(node.right, nodes_list)
    return idx

def evaluate_tree(nodes, X):
    preds = np.zeros(len(X), dtype=np.uint8)
    for i, x in enumerate(X):
        n = 0
        while True:
            node = nodes[n]
            if node.is_leaf:
                preds[i] = node.class_label
                break
            v = x[node.feature]
            if node.split_type == 0:
                n = node.left if v <= node.threshold else node.right
            else:
                n = node.left if v == node.threshold else node.right
    return preds

def serialize_tree(nodes, d, C):
    magic = 0x44545231  # "DTR1"
    num_nodes = len(nodes)
    header = struct.pack("<4i", magic, num_nodes, d, C)
    body = bytearray()
    for node in nodes:
        if node.is_leaf:
            body += struct.pack("<BBBBii", 1, node.class_label, 0, 0, 0, 0)
        else:
            body += struct.pack("<BBBBii", 0, node.feature, node.split_type, node.threshold, node.left, node.right)
    return header + body

def main():
    card = json.load(open(sys.argv[1]))
    types = card["input"]["types"]
    d = card["input"]["bytes"]
    C = card["classes"]

    X_bytes = b"".join(records(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)

    n = len(X)
    val_size = n // 5
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    param_grid = {
        "max_depth": [5, 6, 7, 8, 9, 10],
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf": [1, 2, 5, 10]
    }
    best_acc = -1.0
    best_params = None
    best_tree = None

    for max_depth in param_grid["max_depth"]:
        for min_split in param_grid["min_samples_split"]:
            for min_leaf in param_grid["min_samples_leaf"]:
                root = build_tree(X, y, train_idx, 0, max_depth, min_split, min_leaf, types)
                nodes = []
                flatten_tree(root, nodes)
                preds = evaluate_tree(nodes, X[val_idx])
                acc = (preds == y[val_idx]).mean()
                if acc > best_acc:
                    best_acc = acc
                    best_params = (max_depth, min_split, min_leaf)
                    best_tree = nodes

    max_depth, min_split, min_leaf = best_params
    root = build_tree(X, y, np.arange(n), 0, max_depth, min_split, min_leaf, types)
    nodes = []
    flatten_tree(root, nodes)
    out = serialize_tree(nodes, d, C)
    open(sys.argv[4], "wb").write(out)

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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

typedef struct {
    uint8_t is_leaf;
    uint8_t data1;  // leaf: class; internal: feature
    uint8_t data2;  // leaf: 0; internal: split_type (0 ordinal, 1 categorical)
    uint8_t data3;  // leaf: 0; internal: threshold/category
    int32_t left;
    int32_t right;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | (uint32_t)wb[3]<<24;
    if (magic != 0x44545231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t num_nodes = *(int32_t*)(wb+4);
    int32_t d = *(int32_t*)(wb+8);
    int32_t C = *(int32_t*)(wb+12);
    if (C != 2 || d != 14) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + (long)num_nodes * 16;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node*)(wb + 16);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int nidx = 0;
        while (1) {
            Node *nd = &nodes[nidx];
            if (nd->is_leaf) {
                unsigned char out = nd->data1;
                put_rec(stdout, &out, 1);
                break;
            }
            uint8_t feat = nd->data1;
            uint8_t type = nd->data2;
            uint8_t val  = nd->data3;
            uint8_t xv = xi[feat];
            if (type == 0) {
                nidx = (xv <= val) ? nd->left : nd->right;
            } else {
                nidx = (xv == val) ? nd->left : nd->right;
            }
        }
    }
    return 0;
}
```