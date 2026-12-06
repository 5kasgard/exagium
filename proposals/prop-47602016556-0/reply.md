```hypothesis
We propose a decision-tree family (label-tree). Decision trees naturally handle the ordinal 0..16 pixel features, capture non-linear interactions, and have O(depth) inference cost. On optdigits a shallow tree should exceed label-linear's 0.9613 dev accuracy. If dev accuracy does not beat label-linear, the family is not effective for this task.
```
```python
import json, struct, sys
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

def gini(counts):
    total = counts.sum()
    if total == 0:
        return 0.0
    probs = counts / total
    return 1.0 - np.sum(probs * probs)

def find_best_split(X, y, idx, n_classes):
    n = len(idx)
    if n < 2:
        return None, None, None, None
    parent_counts = np.bincount(y[idx], minlength=n_classes)
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    best_left = None
    best_right = None
    for feat in range(X.shape[1]):
        vals = X[idx, feat]
        # thresholds from 0 to 15 (since values 0..16)
        for thresh in range(16):
            left_mask = vals <= thresh
            right_mask = ~left_mask
            n_left = left_mask.sum()
            n_right = right_mask.sum()
            if n_left == 0 or n_right == 0:
                continue
            left_counts = np.bincount(y[idx[left_mask]], minlength=n_classes)
            right_counts = np.bincount(y[idx[right_mask]], minlength=n_classes)
            g = (n_left * gini(left_counts) + n_right * gini(right_counts)) / n
            if g < best_gini:
                best_gini = g
                best_feat = feat
                best_thresh = thresh
                best_left = idx[left_mask]
                best_right = idx[right_mask]
    return best_feat, best_thresh, best_left, best_right

class Node:
    __slots__ = ('is_leaf', 'class_label', 'feature', 'threshold', 'left', 'right')
    def __init__(self):
        self.is_leaf = False
        self.class_label = 0
        self.feature = 0
        self.threshold = 0
        self.left = -1
        self.right = -1

def build_tree(X, y, idx, depth, max_depth, n_classes, nodes):
    node = Node()
    node_idx = len(nodes)
    nodes.append(node)
    counts = np.bincount(y[idx], minlength=n_classes)
    majority = int(np.argmax(counts))
    if depth == max_depth or len(idx) < 2 or np.all(y[idx] == y[idx[0]]):
        node.is_leaf = True
        node.class_label = majority
        return node_idx
    feat, thresh, left_idx, right_idx = find_best_split(X, y, idx, n_classes)
    if feat is None:
        node.is_leaf = True
        node.class_label = majority
        return node_idx
    node.is_leaf = False
    node.feature = feat
    node.threshold = thresh
    node.left = build_tree(X, y, left_idx, depth+1, max_depth, n_classes, nodes)
    node.right = build_tree(X, y, right_idx, depth+1, max_depth, n_classes, nodes)
    return node_idx

def predict_tree(nodes, x):
    idx = 0
    while True:
        node = nodes[idx]
        if node.is_leaf:
            return node.class_label
        if x[node.feature] <= node.threshold:
            idx = node.left
        else:
            idx = node.right

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    # tuning split: last 20% in file order
    tune_size = int(0.2 * n)
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    best_depth = 1
    best_acc = -1.0
    for max_depth in range(1, 31):
        nodes = []
        build_tree(X, y, train_idx, 0, max_depth, C, nodes)
        correct = 0
        for i in tune_idx:
            pred = predict_tree(nodes, X[i])
            if pred == y[i]:
                correct += 1
        acc = correct / len(tune_idx)
        if acc > best_acc:
            best_acc = acc
            best_depth = max_depth
    # retrain on all data
    nodes = []
    build_tree(X, y, np.arange(n), 0, best_depth, C, nodes)
    # serialize
    magic = 0x54524545  # 'TREE'
    num_nodes = len(nodes)
    out = struct.pack("<4I", magic, num_nodes, d, C)
    for node in nodes:
        if node.is_leaf:
            out += struct.pack("<BBBBiiI", 1, node.class_label, 0, 0, 0, 0, 0)
        else:
            out += struct.pack("<BBBBiiI", 0, 0, node.feature, node.threshold, node.left, node.right, 0)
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
    uint32_t reserved;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x54524545) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t num_nodes = hdr[1];
    uint32_t d = hdr[2];
    uint32_t C = hdr[3];
    if (nw != 16 + num_nodes * 16) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node *)(wb + 16);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        int idx = 0;
        while (1) {
            Node *nd = &nodes[idx];
            if (nd->is_leaf) {
                unsigned char cls = nd->class_label;
                put_rec(stdout, &cls, 1);
                break;
            }
            if (xi[nd->feature] <= nd->threshold) idx = nd->left;
            else idx = nd->right;
        }
    }
    return 0;
}
```